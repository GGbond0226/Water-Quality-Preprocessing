# -*- coding: utf-8 -*-
"""E12B: paired moving-block bootstrap of E12 seed-averaged predictions."""
from __future__ import annotations
import argparse
import math
import warnings
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from paths import E12_DIR

BOOTSTRAP_REPS = 2000
BLOCK_LENGTH_DAYS = 7
BOOTSTRAP_RANDOM_SEED = 20250725
CONFIDENCE_LEVEL = 0.95
BASELINE_KEYWORDS = ("baseline", "基线")
LOCKED_KEYWORDS = ("lockedrule", "locked", "锁定")
REPORTED_TARGETS = ("水温", "溶解氧", "总磷")


def _canonical_scheme(value: object) -> str:
    text = str(value).strip()
    lower = text.lower().replace(" ", "").replace("_", "")
    if any(keyword in lower for keyword in BASELINE_KEYWORDS):
        return "Baseline"
    if any(keyword in lower for keyword in LOCKED_KEYWORDS):
        return "LockedRule"
    raise ValueError(f"无法识别方案类别：{value!r}。需要包含 Baseline 或 LockedRule/锁定。")

def _require_columns(df: pd.DataFrame, columns: Sequence[str], file_label: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"{file_label} 缺少必要列：{missing}\n"
            f"实际列名：{df.columns.tolist()}"
        )

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))

def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.nanstd(y_true) == 0:
        return float("nan")
    return float(r2_score(y_true, y_pred))

def relative_improvement(baseline_value: float, candidate_value: float) -> float:
    """误差指标的相对改善率；正值表示 candidate 更好。"""
    if not np.isfinite(baseline_value) or baseline_value == 0 or not np.isfinite(candidate_value):
        return float("nan")
    return float((baseline_value - candidate_value) / baseline_value * 100.0)

def _read_csv_robust(path: Path) -> pd.DataFrame:
    last_error: Optional[Exception] = None
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    return pd.read_csv(path)

def load_seed_mean_predictions(path: Path) -> pd.DataFrame:
    df = _read_csv_robust(path)
    _require_columns(
        df,
        ["指标", "方案类别", "目标日期", "真实值", "预测均值"],
        "种子均值预测",
    )
    df = df.copy()
    df["方案标准名"] = df["方案类别"].map(_canonical_scheme)
    df["目标日期"] = pd.to_datetime(df["目标日期"], errors="coerce").dt.normalize()
    df["真实值"] = pd.to_numeric(df["真实值"], errors="coerce")
    df["预测均值"] = pd.to_numeric(df["预测均值"], errors="coerce")
    df = df.dropna(subset=["指标", "方案标准名", "目标日期", "真实值", "预测均值"])

    # 同一指标-方案-日期若意外重复，则预测取均值；真实值必须一致。
    true_nunique = (
        df.groupby(["指标", "方案标准名", "目标日期"], dropna=False)["真实值"]
        .nunique(dropna=True)
    )
    if (true_nunique > 1).any():
        bad = true_nunique[true_nunique > 1].head(10)
        raise ValueError(f"种子均值预测中同一日期存在多个真实值：\n{bad}")

    aggregation = {
        "真实值": "first",
        "预测均值": "mean",
    }
    for optional_col in ["站点", "实验编号", "预测标准差", "随机种子数"]:
        if optional_col in df.columns:
            aggregation[optional_col] = "first"

    df = (
        df.groupby(["指标", "方案标准名", "目标日期"], as_index=False)
        .agg(aggregation)
        .sort_values(["指标", "目标日期", "方案标准名"])
        .reset_index(drop=True)
    )
    return df

def build_paired_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    base = predictions[predictions["方案标准名"] == "Baseline"][
        ["指标", "目标日期", "真实值", "预测均值"]
    ].rename(columns={"真实值": "真实值_B", "预测均值": "Baseline预测"})

    locked = predictions[predictions["方案标准名"] == "LockedRule"][
        ["指标", "目标日期", "真实值", "预测均值"]
    ].rename(columns={"真实值": "真实值_L", "预测均值": "LockedRule预测"})

    paired = base.merge(locked, on=["指标", "目标日期"], how="inner", validate="one_to_one")
    if paired.empty:
        raise ValueError("Baseline 与 LockedRule 没有可配对的预测日期。")

    difference = np.abs(paired["真实值_B"].to_numpy() - paired["真实值_L"].to_numpy())
    tolerance = 1e-10 + 1e-8 * np.maximum(
        np.abs(paired["真实值_B"].to_numpy()),
        np.abs(paired["真实值_L"].to_numpy()),
    )
    if np.any(difference > tolerance):
        bad = paired.loc[difference > tolerance].head(10)
        raise ValueError(f"Baseline 与 LockedRule 的真实值不一致：\n{bad}")

    paired["真实值"] = paired[["真实值_B", "真实值_L"]].mean(axis=1)
    paired = paired.drop(columns=["真实值_B", "真实值_L"])
    paired = paired.sort_values(["指标", "目标日期"]).reset_index(drop=True)
    return paired

def _consecutive_block_indices(
    dates: pd.Series,
    requested_length: int,
) -> Tuple[List[np.ndarray], int]:
    """生成只包含连续自然日的重叠移动区块。必要时自动缩短区块。"""
    date_values = pd.to_datetime(dates).to_numpy(dtype="datetime64[D]").astype("int64")
    n = len(date_values)
    if n == 0:
        return [], 0

    max_length = min(max(1, requested_length), n)
    for length in range(max_length, 0, -1):
        blocks: List[np.ndarray] = []
        for start in range(0, n - length + 1):
            idx = np.arange(start, start + length, dtype=int)
            if length == 1 or np.all(np.diff(date_values[idx]) == 1):
                blocks.append(idx)
        if blocks:
            return blocks, length
    return [], 0

def _sample_moving_blocks(
    rng: np.random.Generator,
    blocks: Sequence[np.ndarray],
    n_required: int,
) -> np.ndarray:
    sampled: List[int] = []
    while len(sampled) < n_required:
        block = blocks[int(rng.integers(0, len(blocks)))]
        sampled.extend(block.tolist())
    return np.asarray(sampled[:n_required], dtype=int)

def _percentile_interval(values: np.ndarray, confidence_level: float) -> Tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    alpha = 1.0 - confidence_level
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)

def _ci_conclusion(low: float, high: float) -> str:
    if not np.isfinite(low) or not np.isfinite(high):
        return "无法判断"
    if low > 0:
        return "95%CI完全大于0：支持LockedRule稳定改善"
    if high < 0:
        return "95%CI完全小于0：支持LockedRule稳定恶化"
    return "95%CI跨0：改善方向存在时间采样不确定性"

def run_s2_block_bootstrap(
    paired: pd.DataFrame,
    reps: int,
    block_length: int,
    master_seed: int,
    confidence_level: float,
) -> pd.DataFrame:
    if reps < 200:
        warnings.warn("Bootstrap次数低于200，区间可能不稳定。正式分析建议至少2000次。")
    if block_length < 1:
        raise ValueError("区块长度必须至少为1天。")

    rows: List[Dict[str, object]] = []

    for target, group in paired.groupby("指标", sort=False):
        group = group.sort_values("目标日期").dropna(
            subset=["真实值", "Baseline预测", "LockedRule预测"]
        )
        n = len(group)
        if n < 3:
            warnings.warn(f"{target} 有效样本不足3，跳过Bootstrap。")
            continue

        y = group["真实值"].to_numpy(dtype=float)
        pred_b = group["Baseline预测"].to_numpy(dtype=float)
        pred_l = group["LockedRule预测"].to_numpy(dtype=float)

        full_rmse_b = rmse(y, pred_b)
        full_rmse_l = rmse(y, pred_l)
        full_mae_b = mae(y, pred_b)
        full_mae_l = mae(y, pred_l)
        full_r2_b = safe_r2(y, pred_b)
        full_r2_l = safe_r2(y, pred_l)

        blocks, effective_length = _consecutive_block_indices(
            group["目标日期"], block_length
        )
        if not blocks:
            warnings.warn(f"{target} 无法构造移动区块，跳过。")
            continue

        target_seed = master_seed + int(zlib.crc32(str(target).encode("utf-8")))
        rng = np.random.default_rng(target_seed)

        # 先生成所有重采样索引，再用 NumPy 向量化计算指标。
        # 对 2000 次 Bootstrap，这比逐次调用 sklearn 指标函数明显更快。
        bootstrap_indices = np.empty((reps, n), dtype=np.int32)
        for i in range(reps):
            bootstrap_indices[i, :] = _sample_moving_blocks(rng, blocks, n)

        y_i = y[bootstrap_indices]
        err_b_i = (y - pred_b)[bootstrap_indices]
        err_l_i = (y - pred_l)[bootstrap_indices]

        rb = np.sqrt(np.mean(np.square(err_b_i), axis=1))
        rl = np.sqrt(np.mean(np.square(err_l_i), axis=1))
        mb = np.mean(np.abs(err_b_i), axis=1)
        ml = np.mean(np.abs(err_l_i), axis=1)

        rmse_improvement = np.divide(
            rb - rl,
            rb,
            out=np.full_like(rb, np.nan, dtype=float),
            where=rb != 0,
        ) * 100.0
        rmse_difference = rb - rl
        mae_improvement = np.divide(
            mb - ml,
            mb,
            out=np.full_like(mb, np.nan, dtype=float),
            where=mb != 0,
        ) * 100.0
        mae_difference = mb - ml

        y_centered = y_i - np.mean(y_i, axis=1, keepdims=True)
        sst = np.sum(np.square(y_centered), axis=1)
        sse_b = np.sum(np.square(err_b_i), axis=1)
        sse_l = np.sum(np.square(err_l_i), axis=1)
        r2b = np.divide(
            -sse_b,
            sst,
            out=np.full_like(sse_b, np.nan, dtype=float),
            where=sst > 0,
        ) + 1.0
        r2l = np.divide(
            -sse_l,
            sst,
            out=np.full_like(sse_l, np.nan, dtype=float),
            where=sst > 0,
        ) + 1.0
        r2_change = r2l - r2b

        rmse_imp_low, rmse_imp_high = _percentile_interval(
            rmse_improvement, confidence_level
        )
        rmse_diff_low, rmse_diff_high = _percentile_interval(
            rmse_difference, confidence_level
        )
        mae_imp_low, mae_imp_high = _percentile_interval(
            mae_improvement, confidence_level
        )
        mae_diff_low, mae_diff_high = _percentile_interval(
            mae_difference, confidence_level
        )
        r2_low, r2_high = _percentile_interval(r2_change, confidence_level)

        rows.append(
            {
                "指标": target,
                "有效测试样本数": n,
                "请求区块长度/d": block_length,
                "实际区块长度/d": effective_length,
                "可用重叠区块数": len(blocks),
                "Bootstrap次数": reps,
                "置信水平": confidence_level,
                "Bootstrap随机种子": target_seed,
                "完整样本_Baseline_RMSE": full_rmse_b,
                "完整样本_LockedRule_RMSE": full_rmse_l,
                "完整样本_RMSE改善率/%": relative_improvement(full_rmse_b, full_rmse_l),
                "Bootstrap_RMSE改善率均值/%": float(np.nanmean(rmse_improvement)),
                "Bootstrap_RMSE改善率中位数/%": float(np.nanmedian(rmse_improvement)),
                "RMSE改善率_CI下限/%": rmse_imp_low,
                "RMSE改善率_CI上限/%": rmse_imp_high,
                "RMSE绝对降低_CI下限": rmse_diff_low,
                "RMSE绝对降低_CI上限": rmse_diff_high,
                "P_RMSE改善大于0": float(np.mean(rmse_improvement > 0)),
                "RMSE结论": _ci_conclusion(rmse_imp_low, rmse_imp_high),
                "完整样本_Baseline_MAE": full_mae_b,
                "完整样本_LockedRule_MAE": full_mae_l,
                "完整样本_MAE改善率/%": relative_improvement(full_mae_b, full_mae_l),
                "Bootstrap_MAE改善率均值/%": float(np.nanmean(mae_improvement)),
                "Bootstrap_MAE改善率中位数/%": float(np.nanmedian(mae_improvement)),
                "MAE改善率_CI下限/%": mae_imp_low,
                "MAE改善率_CI上限/%": mae_imp_high,
                "MAE绝对降低_CI下限": mae_diff_low,
                "MAE绝对降低_CI上限": mae_diff_high,
                "P_MAE改善大于0": float(np.mean(mae_improvement > 0)),
                "MAE结论": _ci_conclusion(mae_imp_low, mae_imp_high),
                "完整样本_Baseline_R2": full_r2_b,
                "完整样本_LockedRule_R2": full_r2_l,
                "完整样本_R2变化": full_r2_l - full_r2_b,
                "R2变化_CI下限": r2_low,
                "R2变化_CI上限": r2_high,
                "P_R2变化大于0": float(np.mean(r2_change > 0)),
                "方法说明": "对种子均值预测做成对移动区块Bootstrap；同一次重采样对Baseline和LockedRule使用相同日期索引",
            }
        )

    return pd.DataFrame(rows)
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=E12_DIR)
    args = parser.parse_args()
    predictions = load_seed_mean_predictions(args.result_dir / "E12_种子均值预测.csv")
    predictions = predictions.loc[predictions["指标"].isin(REPORTED_TARGETS)].copy()
    paired = build_paired_predictions(predictions)
    if set(paired["指标"]) != set(REPORTED_TARGETS):
        raise ValueError("E12 predictions must include paired WT, DO and TP.")
    result = run_s2_block_bootstrap(
        paired, BOOTSTRAP_REPS, BLOCK_LENGTH_DAYS,
        BOOTSTRAP_RANDOM_SEED, CONFIDENCE_LEVEL
    )
    if set(result["指标"]) != set(REPORTED_TARGETS):
        raise ValueError("Bootstrap did not produce all three indicators.")
    output = args.result_dir / "E12_补充验证实验"
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "E12_S2_BlockBootstrap结果.csv", index=False, encoding="utf-8-sig")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
