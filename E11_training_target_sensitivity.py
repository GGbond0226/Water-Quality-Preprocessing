# -*- coding: utf-8 -*-
r"""
E11：插补目标参与训练的敏感性实验
======================================================================

【实验目的】
检验E2中预处理规则的改善是否依赖“插补目标以较低权重参与训练”。
本实验保持输入序列、因果插补结果、数据划分、14 d窗口、模型结构、随机种子、
Baseline方案和E2折内LockedRule均不变，只改变训练目标日的样本权重。

【两种训练标签策略】
W 加权插补目标（原主方案）：
    真实目标=1.00，短缺失插补目标=0.30，中等缺失插补目标=0.10，长缺失=0
O 仅真实目标：
    真实目标=1.00，所有插补目标=0

注意：历史输入窗口仍使用阶段1生成的因果插补序列。该设计只检验插补“标签”
是否参与损失，不同时改变输入缺失处理，避免混入新的实验因素。

【默认计算量】
默认复用E2中种子42的W策略结果，只重新训练O策略：
5站点 × 4指标 × 2方案 = 40次LSTM训练。

如将SENSITIVITY_SEEDS改为多个种子，除种子42可复用E2外，其余种子会同时重新
运行W和O两种策略。

【输入】
OUTPUT_ROOT/E2_留一站点规则验证/
├─ E2_锁定规则.json
├─ E2_外部站点测试结果.csv
└─ E2_外部站点预测明细.csv

【输出】
OUTPUT_ROOT/E11_插补目标敏感性实验/
├─ E11_单次结果.csv
├─ E11_预测明细.csv
├─ E11_预处理规则改善率比较.csv
├─ E11_标签策略影响比较.csv
├─ E11_指标级汇总.csv
├─ E11_改善方向一致性.csv
└─ E11_插补目标敏感性实验.xlsx

【运行方式】
将本文件与ei_common.py放在同一目录，在PyCharm中直接运行本文件。
正式实验请保持ei_common.py中的MAIN_MODEL="LSTM"、FAST_MODE=False。
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

import ei_common as core


# ==============================================================================
# 0. 用户配置区
# ==============================================================================

# 最低版本使用一个种子，与E2保持一致；计算资源充足时可改为[42, 2024, 3407]。
SENSITIVITY_SEEDS = [42]

# True：种子42的原加权策略直接复用E2结果，仅训练“仅真实目标”策略。
REUSE_E2_WEIGHTED_RESULTS = True

# 是否保存逐日预测明细。建议保持True，便于后续误差分析。
SAVE_PREDICTIONS = True

OUTPUT_DIR_NAME = "E11_插补目标敏感性实验"

# 两种策略的权重固定写在本实验中，避免修改ei_common.py。
WEIGHT_STRATEGIES: Dict[str, Dict[str, float]] = {
    "W_加权插补目标": {
        "observed": 1.00,
        "short": 0.30,
        "medium": 0.10,
        "long": 0.00,
    },
    "O_仅真实目标": {
        "observed": 1.00,
        "short": 0.00,
        "medium": 0.00,
        "long": 0.00,
    },
}


# ==============================================================================
# 1. 前序结果与临时权重配置
# ==============================================================================


def e2_dir() -> Path:
    return Path(core.OUTPUT_ROOT) / "E2_留一站点规则验证"


def require_e2_file(filename: str) -> Path:
    path = e2_dir() / filename
    if not path.exists():
        raise FileNotFoundError(
            f"缺少E2前序结果：{path}\n请先运行E2_loso_selection_and_test.py。"
        )
    return path


def load_e2_artifacts() -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    rules = core.load_json(require_e2_file("E2_锁定规则.json"))
    if not bool(rules.get("locked")):
        raise ValueError("E2规则文件未标记locked=true。")

    results = core.read_csv_safely(require_e2_file("E2_外部站点测试结果.csv"))
    predictions = core.read_csv_safely(require_e2_file("E2_外部站点预测明细.csv"))
    if "日期" in predictions.columns:
        predictions["日期"] = pd.to_datetime(predictions["日期"], errors="coerce")
    if "输入窗口末日" in predictions.columns:
        predictions["输入窗口末日"] = pd.to_datetime(
            predictions["输入窗口末日"], errors="coerce"
        )
    return rules, results, predictions


@contextmanager
def temporary_training_weights(strategy: Dict[str, float]) -> Iterator[None]:
    """临时修改ei_common模块中的训练样本权重，退出时无条件恢复。"""
    old_values = {
        "OBSERVED_WEIGHT": core.OBSERVED_WEIGHT,
        "SHORT_GAP_WEIGHT": core.SHORT_GAP_WEIGHT,
        "MEDIUM_GAP_WEIGHT": core.MEDIUM_GAP_WEIGHT,
        "LONG_GAP_WEIGHT": core.LONG_GAP_WEIGHT,
    }
    core.OBSERVED_WEIGHT = float(strategy["observed"])
    core.SHORT_GAP_WEIGHT = float(strategy["short"])
    core.MEDIUM_GAP_WEIGHT = float(strategy["medium"])
    core.LONG_GAP_WEIGHT = float(strategy["long"])
    try:
        yield
    finally:
        core.OBSERVED_WEIGHT = old_values["OBSERVED_WEIGHT"]
        core.SHORT_GAP_WEIGHT = old_values["SHORT_GAP_WEIGHT"]
        core.MEDIUM_GAP_WEIGHT = old_values["MEDIUM_GAP_WEIGHT"]
        core.LONG_GAP_WEIGHT = old_values["LONG_GAP_WEIGHT"]


def add_strategy_metadata(
    frame: pd.DataFrame,
    strategy_name: str,
    strategy: Dict[str, float],
    source: str,
) -> pd.DataFrame:
    out = frame.copy()
    out["标签策略"] = strategy_name
    out["真实目标权重"] = float(strategy["observed"])
    out["短缺失目标权重"] = float(strategy["short"])
    out["中等缺失目标权重"] = float(strategy["medium"])
    out["长缺失目标权重"] = float(strategy["long"])
    out["结果来源"] = source
    return out


# ==============================================================================
# 2. 复用E2原主方案与运行新策略
# ==============================================================================


def can_reuse_e2_seed(
    seed: int,
    e2_results: pd.DataFrame,
    e2_predictions: pd.DataFrame,
) -> bool:
    if not REUSE_E2_WEIGHTED_RESULTS or int(seed) != int(core.RULE_DEVELOPMENT_SEED):
        return False
    required_results = {"站点", "指标", "方案类别", "随机种子", "模型"}
    required_predictions = {"站点", "指标", "方案类别", "真实值", "预测值"}
    if not required_results.issubset(e2_results.columns):
        return False
    if not required_predictions.issubset(e2_predictions.columns):
        return False

    subset = e2_results[
        e2_results["随机种子"].eq(seed)
        & e2_results["模型"].astype(str).str.upper().eq(core.MAIN_MODEL.upper())
    ]
    expected_rows = len(core.RUN_STATIONS) * len(core.RUN_TARGETS) * 2
    return len(subset) >= expected_rows


def reuse_e2_weighted_strategy(
    seed: int,
    e2_results: pd.DataFrame,
    e2_predictions: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    strategy_name = "W_加权插补目标"
    strategy = WEIGHT_STRATEGIES[strategy_name]

    result_subset = e2_results[
        e2_results["随机种子"].eq(seed)
        & e2_results["模型"].astype(str).str.upper().eq(core.MAIN_MODEL.upper())
        & e2_results["站点"].isin(core.RUN_STATIONS)
        & e2_results["指标"].isin(core.RUN_TARGETS)
    ].copy()
    result_subset = add_strategy_metadata(
        result_subset, strategy_name, strategy, "复用E2原主方案"
    )

    prediction_subset = e2_predictions[
        e2_predictions["站点"].isin(core.RUN_STATIONS)
        & e2_predictions["指标"].isin(core.RUN_TARGETS)
    ].copy()
    if "模型" in prediction_subset.columns:
        prediction_subset = prediction_subset[
            prediction_subset["模型"].astype(str).str.upper().eq(core.MAIN_MODEL.upper())
        ]
    prediction_subset["随机种子"] = int(seed)
    prediction_subset = add_strategy_metadata(
        prediction_subset, strategy_name, strategy, "复用E2原主方案"
    )
    return result_subset, prediction_subset


def run_one_strategy_seed(
    rules: Dict[str, Any],
    strategy_name: str,
    strategy: Dict[str, float],
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    result_rows: List[Dict[str, Any]] = []
    prediction_tables: List[pd.DataFrame] = []

    with temporary_training_weights(strategy):
        for station in core.RUN_STATIONS:
            station_rules = rules["rules_by_external_station"].get(station)
            if station_rules is None:
                raise KeyError(f"E2规则文件缺少外部站点：{station}")

            for target in core.RUN_TARGETS:
                locked_exp_id = str(station_rules[target])
                comparisons = [
                    ("Baseline", core.BASELINE_IDS[target]),
                    ("LockedRule", locked_exp_id),
                ]
                for role, exp_id in comparisons:
                    print(
                        f"[E11] strategy={strategy_name} | seed={seed} | "
                        f"{station} | {target} | {role} | {exp_id}"
                    )
                    result, prediction = core.run_experiment(
                        station=station,
                        spec=core.spec_by_id(exp_id),
                        seed=int(seed),
                        model_type=core.MAIN_MODEL,
                        evaluation_stage="test",
                        return_predictions=SAVE_PREDICTIONS,
                    )
                    result["方案类别"] = role
                    result["锁定规则来源"] = "E2其余四站点验证集"
                    result_rows.append(result)

                    if prediction is not None:
                        prediction["方案类别"] = role
                        prediction["随机种子"] = int(seed)
                        prediction_tables.append(prediction)

    results = pd.DataFrame(result_rows)
    predictions = (
        pd.concat(prediction_tables, ignore_index=True)
        if prediction_tables else pd.DataFrame()
    )
    results = add_strategy_metadata(
        results, strategy_name, strategy, "E11重新训练"
    )
    if not predictions.empty:
        predictions = add_strategy_metadata(
            predictions, strategy_name, strategy, "E11重新训练"
        )
    return results, predictions


# ==============================================================================
# 3. 结果比较
# ==============================================================================


def relative_improvement(baseline: float, proposed: float) -> float:
    if not np.isfinite(baseline) or baseline == 0 or not np.isfinite(proposed):
        return np.nan
    return float((baseline - proposed) / baseline * 100.0)


def compute_rule_improvements(results: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    group_cols = ["标签策略", "随机种子", "站点", "指标"]
    for keys, group in results.groupby(group_cols, dropna=False):
        strategy_name, seed, station, target = keys
        baseline = group[group["方案类别"].eq("Baseline")]
        locked = group[group["方案类别"].eq("LockedRule")]
        if len(baseline) != 1 or len(locked) != 1:
            continue
        b = baseline.iloc[0]
        l = locked.iloc[0]
        rows.append({
            "标签策略": strategy_name,
            "随机种子": int(seed),
            "站点": station,
            "指标": target,
            "Baseline实验编号": b["实验编号"],
            "Locked实验编号": l["实验编号"],
            "Baseline训练样本数": b.get("训练样本数", np.nan),
            "Locked训练样本数": l.get("训练样本数", np.nan),
            "Baseline_RMSE": b.get("Test_RMSE", np.nan),
            "Locked_RMSE": l.get("Test_RMSE", np.nan),
            "RMSE改善率/%": relative_improvement(
                float(b.get("Test_RMSE", np.nan)),
                float(l.get("Test_RMSE", np.nan)),
            ),
            "Baseline_MAE": b.get("Test_MAE", np.nan),
            "Locked_MAE": l.get("Test_MAE", np.nan),
            "MAE改善率/%": relative_improvement(
                float(b.get("Test_MAE", np.nan)),
                float(l.get("Test_MAE", np.nan)),
            ),
            "Baseline_MAPE": b.get("Test_MAPE", np.nan),
            "Locked_MAPE": l.get("Test_MAPE", np.nan),
            "MAPE改善率/%": relative_improvement(
                float(b.get("Test_MAPE", np.nan)),
                float(l.get("Test_MAPE", np.nan)),
            ),
            "Baseline_R2": b.get("Test_R2", np.nan),
            "Locked_R2": l.get("Test_R2", np.nan),
            "R2变化": float(l.get("Test_R2", np.nan) - b.get("Test_R2", np.nan)),
        })
    return pd.DataFrame(rows)


def compute_strategy_effect(results: pd.DataFrame) -> pd.DataFrame:
    """比较相同方案下，仅真实目标相对加权插补目标的变化。正值表示仅真实目标更优。"""
    rows: List[Dict[str, Any]] = []
    group_cols = ["随机种子", "站点", "指标", "方案类别"]
    for keys, group in results.groupby(group_cols, dropna=False):
        seed, station, target, role = keys
        weighted = group[group["标签策略"].eq("W_加权插补目标")]
        observed_only = group[group["标签策略"].eq("O_仅真实目标")]
        if len(weighted) != 1 or len(observed_only) != 1:
            continue
        w = weighted.iloc[0]
        o = observed_only.iloc[0]
        rows.append({
            "随机种子": int(seed),
            "站点": station,
            "指标": target,
            "方案类别": role,
            "实验编号": o["实验编号"],
            "加权训练样本数": w.get("训练样本数", np.nan),
            "仅真实训练样本数": o.get("训练样本数", np.nan),
            "训练样本减少数": float(
                w.get("训练样本数", np.nan) - o.get("训练样本数", np.nan)
            ),
            "加权_RMSE": w.get("Test_RMSE", np.nan),
            "仅真实_RMSE": o.get("Test_RMSE", np.nan),
            "仅真实相对加权_RMSE变化/%": relative_improvement(
                float(w.get("Test_RMSE", np.nan)),
                float(o.get("Test_RMSE", np.nan)),
            ),
            "加权_MAE": w.get("Test_MAE", np.nan),
            "仅真实_MAE": o.get("Test_MAE", np.nan),
            "仅真实相对加权_MAE变化/%": relative_improvement(
                float(w.get("Test_MAE", np.nan)),
                float(o.get("Test_MAE", np.nan)),
            ),
            "加权_R2": w.get("Test_R2", np.nan),
            "仅真实_R2": o.get("Test_R2", np.nan),
            "仅真实相对加权_R2变化": float(
                o.get("Test_R2", np.nan) - w.get("Test_R2", np.nan)
            ),
        })
    return pd.DataFrame(rows)


def compute_indicator_summary(improvements: pd.DataFrame) -> pd.DataFrame:
    if improvements.empty:
        return pd.DataFrame()
    return (
        improvements.groupby(["标签策略", "指标"], as_index=False)
        .agg(
            站点种子组合数=("RMSE改善率/%", "count"),
            RMSE改善率均值=("RMSE改善率/%", "mean"),
            RMSE改善率中位数=("RMSE改善率/%", "median"),
            RMSE改善组合数=("RMSE改善率/%", lambda s: int((s > 0).sum())),
            MAE改善率均值=("MAE改善率/%", "mean"),
            MAE改善率中位数=("MAE改善率/%", "median"),
            MAE改善组合数=("MAE改善率/%", lambda s: int((s > 0).sum())),
            R2平均变化=("R2变化", "mean"),
        )
    )


def compute_direction_consistency(improvements: pd.DataFrame) -> pd.DataFrame:
    weighted = improvements[
        improvements["标签策略"].eq("W_加权插补目标")
    ][["随机种子", "站点", "指标", "RMSE改善率/%", "MAE改善率/%"]].rename(
        columns={
            "RMSE改善率/%": "W_RMSE改善率/%",
            "MAE改善率/%": "W_MAE改善率/%",
        }
    )
    observed = improvements[
        improvements["标签策略"].eq("O_仅真实目标")
    ][["随机种子", "站点", "指标", "RMSE改善率/%", "MAE改善率/%"]].rename(
        columns={
            "RMSE改善率/%": "O_RMSE改善率/%",
            "MAE改善率/%": "O_MAE改善率/%",
        }
    )
    merged = weighted.merge(observed, on=["随机种子", "站点", "指标"], how="inner")
    if merged.empty:
        return merged
    merged["RMSE改善方向一致"] = (
        np.sign(merged["W_RMSE改善率/%"]) == np.sign(merged["O_RMSE改善率/%"])
    )
    merged["MAE改善方向一致"] = (
        np.sign(merged["W_MAE改善率/%"]) == np.sign(merged["O_MAE改善率/%"])
    )
    merged["RMSE核心结论"] = np.where(
        (merged["W_RMSE改善率/%"] > 0) & (merged["O_RMSE改善率/%"] > 0),
        "两种标签策略下均改善",
        np.where(
            (merged["W_RMSE改善率/%"] <= 0) & (merged["O_RMSE改善率/%"] <= 0),
            "两种标签策略下均未改善",
            "改善方向随标签策略改变",
        ),
    )
    return merged


# ==============================================================================
# 4. 主程序
# ==============================================================================


def main() -> None:
    if not SENSITIVITY_SEEDS:
        raise ValueError("SENSITIVITY_SEEDS不能为空。")
    if len(set(SENSITIVITY_SEEDS)) != len(SENSITIVITY_SEEDS):
        raise ValueError("SENSITIVITY_SEEDS中存在重复随机种子。")

    core.validate_basic_configuration(require_tensorflow=True)
    if core.FAST_MODE:
        print("警告：当前FAST_MODE=True，仅适合流程检查，不可用于论文正式结果。")

    rules, e2_results, e2_predictions = load_e2_artifacts()
    output_dir = core.ensure_dir(Path(core.OUTPUT_ROOT) / OUTPUT_DIR_NAME)

    all_results: List[pd.DataFrame] = []
    all_predictions: List[pd.DataFrame] = []

    for seed in SENSITIVITY_SEEDS:
        if can_reuse_e2_seed(seed, e2_results, e2_predictions):
            print(f"[E11] seed={seed}：复用E2的W_加权插补目标结果。")
            reused_results, reused_predictions = reuse_e2_weighted_strategy(
                seed=seed,
                e2_results=e2_results,
                e2_predictions=e2_predictions,
            )
            all_results.append(reused_results)
            if SAVE_PREDICTIONS and not reused_predictions.empty:
                all_predictions.append(reused_predictions)
        else:
            weighted_name = "W_加权插补目标"
            weighted_results, weighted_predictions = run_one_strategy_seed(
                rules=rules,
                strategy_name=weighted_name,
                strategy=WEIGHT_STRATEGIES[weighted_name],
                seed=int(seed),
            )
            all_results.append(weighted_results)
            if SAVE_PREDICTIONS and not weighted_predictions.empty:
                all_predictions.append(weighted_predictions)

        observed_name = "O_仅真实目标"
        observed_results, observed_predictions = run_one_strategy_seed(
            rules=rules,
            strategy_name=observed_name,
            strategy=WEIGHT_STRATEGIES[observed_name],
            seed=int(seed),
        )
        all_results.append(observed_results)
        if SAVE_PREDICTIONS and not observed_predictions.empty:
            all_predictions.append(observed_predictions)

    results = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
    predictions = (
        pd.concat(all_predictions, ignore_index=True)
        if all_predictions else pd.DataFrame()
    )
    if results.empty:
        raise RuntimeError("E11未生成任何实验结果。")

    improvements = compute_rule_improvements(results)
    strategy_effect = compute_strategy_effect(results)
    indicator_summary = compute_indicator_summary(improvements)
    direction_consistency = compute_direction_consistency(improvements)

    results.to_csv(
        output_dir / "E11_单次结果.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if SAVE_PREDICTIONS and not predictions.empty:
        predictions.to_csv(
            output_dir / "E11_预测明细.csv",
            index=False,
            encoding="utf-8-sig",
        )
    improvements.to_csv(
        output_dir / "E11_预处理规则改善率比较.csv",
        index=False,
        encoding="utf-8-sig",
    )
    strategy_effect.to_csv(
        output_dir / "E11_标签策略影响比较.csv",
        index=False,
        encoding="utf-8-sig",
    )
    indicator_summary.to_csv(
        output_dir / "E11_指标级汇总.csv",
        index=False,
        encoding="utf-8-sig",
    )
    direction_consistency.to_csv(
        output_dir / "E11_改善方向一致性.csv",
        index=False,
        encoding="utf-8-sig",
    )

    excel_sheets: Dict[str, pd.DataFrame] = {
        "单次结果": results,
        "规则改善率": improvements,
        "标签策略影响": strategy_effect,
        "指标级汇总": indicator_summary,
        "方向一致性": direction_consistency,
    }
    if SAVE_PREDICTIONS and not predictions.empty:
        excel_sheets["预测明细"] = predictions
    core.save_excel(
        output_dir / "E11_插补目标敏感性实验.xlsx",
        excel_sheets,
    )

    print("\nE11运行完成。")
    print(f"输出目录：{output_dir}")
    print("正RMSE改善率表示LockedRule优于Baseline。")
    print("标签策略影响表中正值表示仅真实目标训练的误差低于加权方案。")


if __name__ == "__main__":
    main()
