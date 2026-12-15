# -*- coding: utf-8 -*-
r"""
E10：E2外部站点预测误差的移动区块Bootstrap不确定性分析
======================================================================

【实验目的】
E2已经给出Baseline与LockedRule在测试集上的点估计。本实验不重新训练模型，
直接读取E2逐日预测明细，通过配对移动区块Bootstrap评估RMSE和MAE改善率的
时间采样不确定性。

【统计原则】
1. Baseline和LockedRule始终使用完全相同的Bootstrap抽样日期；
2. 以连续日历区块重采样，保留短期时间依赖和测试期缺失日期结构；
3. 14 d为主区块长度，与模型输入窗口一致；7 d作为敏感性分析；
4. 95%置信区间完全大于0表示改善方向具有较强时间样本稳健性；
5. 置信区间跨0不等于方案无效，只表示点估计不足以排除测试期采样波动。

【输入】
默认读取：
OUTPUT_ROOT/E2_留一站点规则验证/E2_外部站点预测明细.csv

【输出】
OUTPUT_ROOT/E10_移动区块Bootstrap不确定性分析/
├─ E10_站点指标Bootstrap结果.csv
├─ E10_指标级宏平均Bootstrap结果.csv
└─ E10_移动区块Bootstrap不确定性分析.xlsx

【运行方式】
将本文件与ei_common.py放在同一目录，在PyCharm中直接运行本文件。
本实验不需要TensorFlow，也不需要重新运行E2。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

import ei_common as core


# ==============================================================================
# 0. 用户配置区
# ==============================================================================

# None：自动读取OUTPUT_ROOT下的E2预测明细。
E2_PREDICTION_FILE: Optional[Path] = None

BOOTSTRAP_REPEATS = 5000
BLOCK_LENGTHS_DAYS = [14, 7]  # 第一个为主分析，第二个为敏感性分析
CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_RANDOM_SEED = 20260723

# 设为True会额外保存每次Bootstrap抽样的改善率，文件可能较大。
SAVE_BOOTSTRAP_DRAWS = False

OUTPUT_DIR_NAME = "E10_移动区块Bootstrap不确定性分析"


# ==============================================================================
# 1. 输入校验与配对整理
# ==============================================================================

REQUIRED_COLUMNS = {
    "日期", "站点", "指标", "方案类别", "真实值", "预测值"
}


def resolve_prediction_file() -> Path:
    if E2_PREDICTION_FILE is not None:
        path = Path(E2_PREDICTION_FILE)
    else:
        path = (
            Path(core.OUTPUT_ROOT)
            / "E2_留一站点规则验证"
            / "E2_外部站点预测明细.csv"
        )
    if not path.exists():
        raise FileNotFoundError(
            f"未找到E2预测明细：{path}\n"
            "请先运行E2，或在本文件顶部设置E2_PREDICTION_FILE。"
        )
    return path


def load_prediction_details(path: Path) -> pd.DataFrame:
    df = core.read_csv_safely(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"E2预测明细缺少必要字段：{sorted(missing)}")

    out = df.copy()
    out["日期"] = pd.to_datetime(out["日期"], errors="coerce")
    out["真实值"] = pd.to_numeric(out["真实值"], errors="coerce")
    out["预测值"] = pd.to_numeric(out["预测值"], errors="coerce")
    out = out.dropna(subset=["日期", "站点", "指标", "方案类别", "真实值", "预测值"])
    out = out[out["方案类别"].isin(["Baseline", "LockedRule"])].copy()
    if out.empty:
        raise ValueError("E2预测明细中没有Baseline与LockedRule记录。")
    return out


def pair_baseline_locked(group: pd.DataFrame) -> pd.DataFrame:
    baseline = (
        group[group["方案类别"].eq("Baseline")]
        [["日期", "真实值", "预测值"]]
        .rename(columns={"真实值": "真实值_B", "预测值": "预测值_B"})
    )
    locked = (
        group[group["方案类别"].eq("LockedRule")]
        [["日期", "真实值", "预测值"]]
        .rename(columns={"真实值": "真实值_L", "预测值": "预测值_L"})
    )

    if baseline["日期"].duplicated().any() or locked["日期"].duplicated().any():
        raise ValueError("同一站点—指标—方案中存在重复日期，无法进行一对一配对。")

    paired = baseline.merge(locked, on="日期", how="inner", validate="one_to_one")
    paired = paired.sort_values("日期").reset_index(drop=True)
    if paired.empty:
        raise ValueError("Baseline与LockedRule没有共同评价日期。")

    true_difference = np.abs(
        paired["真实值_B"].to_numpy(float) - paired["真实值_L"].to_numpy(float)
    )
    tolerance = 1e-8 + 1e-8 * np.maximum(
        np.abs(paired["真实值_B"].to_numpy(float)),
        np.abs(paired["真实值_L"].to_numpy(float)),
    )
    if np.any(true_difference > tolerance):
        raise ValueError("Baseline与LockedRule在相同日期的真实值不一致。")

    paired["真实值"] = paired["真实值_B"]
    return paired[["日期", "真实值", "预测值_B", "预测值_L"]]


# ==============================================================================
# 2. 连续日历移动区块Bootstrap
# ==============================================================================


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def improvement_rate(baseline_value: float, locked_value: float) -> float:
    if not np.isfinite(baseline_value) or baseline_value == 0:
        return np.nan
    return float((baseline_value - locked_value) / baseline_value * 100.0)


def build_daily_arrays(paired: pd.DataFrame) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]:
    """将成对评价记录重索引到完整测试日历，缺失评价日保留为NaN。"""
    start = paired["日期"].min()
    end = paired["日期"].max()
    calendar = pd.date_range(start, end, freq="D")
    daily = paired.set_index("日期").reindex(calendar)
    return (
        calendar,
        daily["真实值"].to_numpy(float),
        daily["预测值_B"].to_numpy(float),
        daily["预测值_L"].to_numpy(float),
    )


def sample_calendar_block_positions(
    valid_mask: np.ndarray,
    block_length: int,
    sample_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    从完整日历中有放回抽取连续区块，并收集区块内存在成对评价记录的位置。
    直到获得sample_size个有效位置，最后截断为固定样本量。
    """
    n_calendar = int(len(valid_mask))
    if block_length <= 0:
        raise ValueError("区块长度必须为正整数。")
    if block_length > n_calendar:
        raise ValueError(
            f"区块长度{block_length} d大于测试日历跨度{n_calendar} d。"
        )

    starts = np.arange(0, n_calendar - block_length + 1, dtype=int)
    eligible_starts = [
        int(start)
        for start in starts
        if bool(valid_mask[start:start + block_length].any())
    ]
    if not eligible_starts:
        raise ValueError("所有候选日历区块均不包含有效成对评价记录。")

    collected: List[int] = []
    max_attempts = max(1000, sample_size * 100)
    attempts = 0
    while len(collected) < sample_size and attempts < max_attempts:
        start = int(rng.choice(eligible_starts))
        block_positions = np.arange(start, start + block_length, dtype=int)
        valid_positions = block_positions[valid_mask[block_positions]]
        collected.extend(valid_positions.tolist())
        attempts += 1

    if len(collected) < sample_size:
        raise RuntimeError("移动区块抽样未能获得足够有效记录，请检查测试数据。")
    return np.asarray(collected[:sample_size], dtype=int)


def percentile_interval(values: np.ndarray, confidence_level: float) -> Tuple[float, float]:
    alpha = (1.0 - confidence_level) / 2.0
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return np.nan, np.nan
    lower, upper = np.quantile(finite, [alpha, 1.0 - alpha])
    return float(lower), float(upper)


def interval_status(lower: float, upper: float) -> str:
    if not np.isfinite(lower) or not np.isfinite(upper):
        return "无法判断"
    if lower > 0:
        return "95%CI完全大于0"
    if upper < 0:
        return "95%CI完全小于0"
    return "95%CI跨0"


def bootstrap_one_group(
    paired: pd.DataFrame,
    block_length: int,
    repeats: int,
    confidence_level: float,
    seed: int,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    calendar, y_true_daily, pred_b_daily, pred_l_daily = build_daily_arrays(paired)
    valid_mask = (
        np.isfinite(y_true_daily)
        & np.isfinite(pred_b_daily)
        & np.isfinite(pred_l_daily)
    )
    sample_size = int(valid_mask.sum())
    if sample_size < 10:
        raise ValueError(f"有效成对评价样本不足10：n={sample_size}")

    y_true = y_true_daily[valid_mask]
    pred_b = pred_b_daily[valid_mask]
    pred_l = pred_l_daily[valid_mask]
    point_b_rmse = rmse(y_true, pred_b)
    point_l_rmse = rmse(y_true, pred_l)
    point_b_mae = mae(y_true, pred_b)
    point_l_mae = mae(y_true, pred_l)

    rng = np.random.default_rng(seed)
    rmse_improvements = np.empty(repeats, dtype=float)
    mae_improvements = np.empty(repeats, dtype=float)
    rmse_differences = np.empty(repeats, dtype=float)
    mae_differences = np.empty(repeats, dtype=float)

    for i in range(repeats):
        positions = sample_calendar_block_positions(
            valid_mask=valid_mask,
            block_length=block_length,
            sample_size=sample_size,
            rng=rng,
        )
        yt = y_true_daily[positions]
        pb = pred_b_daily[positions]
        pl = pred_l_daily[positions]

        b_rmse = rmse(yt, pb)
        l_rmse = rmse(yt, pl)
        b_mae = mae(yt, pb)
        l_mae = mae(yt, pl)

        rmse_differences[i] = b_rmse - l_rmse
        mae_differences[i] = b_mae - l_mae
        rmse_improvements[i] = improvement_rate(b_rmse, l_rmse)
        mae_improvements[i] = improvement_rate(b_mae, l_mae)

    rmse_ci_low, rmse_ci_high = percentile_interval(rmse_improvements, confidence_level)
    mae_ci_low, mae_ci_high = percentile_interval(mae_improvements, confidence_level)
    rmse_diff_ci_low, rmse_diff_ci_high = percentile_interval(rmse_differences, confidence_level)
    mae_diff_ci_low, mae_diff_ci_high = percentile_interval(mae_differences, confidence_level)

    summary: Dict[str, Any] = {
        "有效配对样本数": sample_size,
        "测试日历起始": calendar.min(),
        "测试日历结束": calendar.max(),
        "测试日历跨度/d": int(len(calendar)),
        "区块长度/d": int(block_length),
        "Bootstrap次数": int(repeats),
        "置信水平": float(confidence_level),
        "Baseline_RMSE": point_b_rmse,
        "Locked_RMSE": point_l_rmse,
        "RMSE点估计改善率/%": improvement_rate(point_b_rmse, point_l_rmse),
        "RMSE改善率Bootstrap均值/%": float(np.nanmean(rmse_improvements)),
        "RMSE改善率CI下限/%": rmse_ci_low,
        "RMSE改善率CI上限/%": rmse_ci_high,
        "RMSE改善概率": float(np.mean(rmse_improvements > 0)),
        "RMSE区间判断": interval_status(rmse_ci_low, rmse_ci_high),
        "RMSE差值点估计": point_b_rmse - point_l_rmse,
        "RMSE差值CI下限": rmse_diff_ci_low,
        "RMSE差值CI上限": rmse_diff_ci_high,
        "Baseline_MAE": point_b_mae,
        "Locked_MAE": point_l_mae,
        "MAE点估计改善率/%": improvement_rate(point_b_mae, point_l_mae),
        "MAE改善率Bootstrap均值/%": float(np.nanmean(mae_improvements)),
        "MAE改善率CI下限/%": mae_ci_low,
        "MAE改善率CI上限/%": mae_ci_high,
        "MAE改善概率": float(np.mean(mae_improvements > 0)),
        "MAE区间判断": interval_status(mae_ci_low, mae_ci_high),
        "MAE差值点估计": point_b_mae - point_l_mae,
        "MAE差值CI下限": mae_diff_ci_low,
        "MAE差值CI上限": mae_diff_ci_high,
    }

    draws = pd.DataFrame({
        "Bootstrap序号": np.arange(1, repeats + 1, dtype=int),
        "区块长度/d": int(block_length),
        "RMSE改善率/%": rmse_improvements,
        "MAE改善率/%": mae_improvements,
        "RMSE差值": rmse_differences,
        "MAE差值": mae_differences,
    })
    return summary, draws


# ==============================================================================
# 3. 指标级宏平均
# ==============================================================================


def aggregate_macro_draws(
    draw_tables: Dict[Tuple[int, str, str], pd.DataFrame],
    block_length: int,
    indicators: Iterable[str],
    confidence_level: float,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    groups: List[Tuple[str, List[Tuple[int, str, str]]]] = []
    for indicator in indicators:
        keys = [
            key for key in draw_tables
            if key[0] == block_length and key[2] == indicator
        ]
        if keys:
            groups.append((indicator, keys))

    all_keys = [key for key in draw_tables if key[0] == block_length]
    if all_keys:
        groups.append(("全部指标_宏平均", all_keys))

    for label, keys in groups:
        rmse_matrix = np.vstack([
            draw_tables[key]["RMSE改善率/%"].to_numpy(float) for key in keys
        ])
        mae_matrix = np.vstack([
            draw_tables[key]["MAE改善率/%"].to_numpy(float) for key in keys
        ])
        rmse_macro = np.nanmean(rmse_matrix, axis=0)
        mae_macro = np.nanmean(mae_matrix, axis=0)
        rmse_low, rmse_high = percentile_interval(rmse_macro, confidence_level)
        mae_low, mae_high = percentile_interval(mae_macro, confidence_level)
        rows.append({
            "指标": label,
            "组合数": int(len(keys)),
            "区块长度/d": int(block_length),
            "Bootstrap次数": int(len(rmse_macro)),
            "RMSE宏平均改善率/%": float(np.nanmean(rmse_macro)),
            "RMSE宏平均CI下限/%": rmse_low,
            "RMSE宏平均CI上限/%": rmse_high,
            "RMSE宏平均改善概率": float(np.mean(rmse_macro > 0)),
            "RMSE区间判断": interval_status(rmse_low, rmse_high),
            "MAE宏平均改善率/%": float(np.nanmean(mae_macro)),
            "MAE宏平均CI下限/%": mae_low,
            "MAE宏平均CI上限/%": mae_high,
            "MAE宏平均改善概率": float(np.mean(mae_macro > 0)),
            "MAE区间判断": interval_status(mae_low, mae_high),
        })
    return pd.DataFrame(rows)




# ==============================================================================
# 4. 主程序
# ==============================================================================


def main() -> None:
    if BOOTSTRAP_REPEATS < 500:
        raise ValueError("正式分析建议BOOTSTRAP_REPEATS至少为2000。")
    if not 0 < CONFIDENCE_LEVEL < 1:
        raise ValueError("CONFIDENCE_LEVEL必须位于0和1之间。")
    if not BLOCK_LENGTHS_DAYS:
        raise ValueError("BLOCK_LENGTHS_DAYS不能为空。")

    input_path = resolve_prediction_file()
    output_dir = core.ensure_dir(Path(core.OUTPUT_ROOT) / OUTPUT_DIR_NAME)
    predictions = load_prediction_details(input_path)

    summary_rows: List[Dict[str, Any]] = []
    draw_tables: Dict[Tuple[int, str, str], pd.DataFrame] = {}
    draw_output_tables: List[pd.DataFrame] = []

    grouped = list(predictions.groupby(["站点", "指标"], sort=False))
    for group_index, ((station, indicator), group) in enumerate(grouped):
        paired = pair_baseline_locked(group)
        for block_length in BLOCK_LENGTHS_DAYS:
            print(
                f"[E10] {station} | {indicator} | block={block_length} d | "
                f"n={len(paired)}"
            )
            # 不同组合使用可复现但彼此不同的随机流。
            seed = (
                int(BOOTSTRAP_RANDOM_SEED)
                + group_index * 1009
                + int(block_length) * 9176
            )
            summary, draws = bootstrap_one_group(
                paired=paired,
                block_length=int(block_length),
                repeats=int(BOOTSTRAP_REPEATS),
                confidence_level=float(CONFIDENCE_LEVEL),
                seed=seed,
            )
            summary.update({"站点": station, "指标": indicator})
            summary_rows.append(summary)
            draw_tables[(int(block_length), str(station), str(indicator))] = draws

            if SAVE_BOOTSTRAP_DRAWS:
                detailed = draws.copy()
                detailed.insert(0, "指标", indicator)
                detailed.insert(0, "站点", station)
                draw_output_tables.append(detailed)

    summary_df = pd.DataFrame(summary_rows)
    macro_frames = [
        aggregate_macro_draws(
            draw_tables=draw_tables,
            block_length=int(block_length),
            indicators=core.RUN_TARGETS,
            confidence_level=float(CONFIDENCE_LEVEL),
        )
        for block_length in BLOCK_LENGTHS_DAYS
    ]
    macro_df = pd.concat(macro_frames, ignore_index=True) if macro_frames else pd.DataFrame()

    summary_df.to_csv(
        output_dir / "E10_站点指标Bootstrap结果.csv",
        index=False,
        encoding="utf-8-sig",
    )
    macro_df.to_csv(
        output_dir / "E10_指标级宏平均Bootstrap结果.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if SAVE_BOOTSTRAP_DRAWS and draw_output_tables:
        pd.concat(draw_output_tables, ignore_index=True).to_csv(
            output_dir / "E10_Bootstrap重复分布.csv",
            index=False,
            encoding="utf-8-sig",
        )

    core.save_excel(
        output_dir / "E10_移动区块Bootstrap不确定性分析.xlsx",
        {
            "站点指标结果": summary_df,
            "指标级宏平均": macro_df,
        },
    )


    print("\nE10运行完成。")
    print(f"输入文件：{input_path}")
    print(f"输出目录：{output_dir}")
    print("说明：正改善率表示LockedRule误差低于Baseline。")


if __name__ == "__main__":
    main()
