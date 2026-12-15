# -*- coding: utf-8 -*-
r"""
EI五站点闭环实验公共核心模块
================================

本文件保存E0—E9共同使用的配置、数据读取、候选方案、样本构建、
LSTM/GRU/HGBR训练接口及评价函数。用户通常只需要在本文件顶部修改
DATA_ROOT与OUTPUT_ROOT。各实验请直接运行同目录下对应的E0—E9脚本。
"""

from __future__ import annotations

import gc
import json
import os
import random
import time
import tracemalloc
import warnings
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from paths import PROCESSED_DIR, RESULTS_DIR, LOCKED_RULES
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

try:
    from scipy.stats import spearmanr
    HAS_SCIPY = True
except Exception:
    spearmanr = None
    HAS_SCIPY = False


try:
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.layers import GRU, LSTM, Dense, Dropout
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam
    HAS_TENSORFLOW = True
except Exception:
    tf = None
    HAS_TENSORFLOW = False

warnings.filterwarnings("ignore")


# ==============================================================================
# 0. 用户配置区：通常只修改这一部分
# ==============================================================================

# 阶段1最终结果总目录。其下直接放五个站点文件夹。
DATA_ROOT = PROCESSED_DIR

# 阶段2实验输出目录，由用户自行决定。
OUTPUT_ROOT = RESULTS_DIR

STATIONS = ["采蒲台", "光淀张庄", "南刘庄", "圈头", "烧车淀"]
TARGETS = ["水温", "溶解氧", "总磷", "藻密度"]

# 调试时可临时只保留部分站点或指标；正式实验必须恢复全部。
RUN_STATIONS = STATIONS.copy()
RUN_TARGETS = TARGETS.copy()

# 与“五站点日尺度预处理代码”的实际输出文件名保持一致。
ALL_DATA_FILE = "all_clean_daily_wide.csv"
OBSERVED_DATA_FILE_CANDIDATES = [
    "daily_mean_after_clean_before_imputation.csv",
    "daily_mean_after_basic_clean_before_imputation.csv",
    "daily_observed_wide.csv",  # 兼容旧版本
]
QUALITY_FILE = "daily_observed_gap_mask.csv"
WINDOW_QUALITY_FILE = "model_window_quality_14d.csv"  # 与阶段1的14 d质量窗口一致
SPLIT_FILE = "daily_split_labels.csv"

# 固定使用下列日期进行时间顺序切分，不再读取阶段1已有的切分标签。
# 总数据范围：2021-03-02 至 2025-11-01（共1706天）。
# 按7:2:1切分：训练1194天、验证341天、测试171天。
# 日期区间均采用左闭右开形式：[开始日期, 结束日期)。
START_DATE = "2021-03-02"
TRAIN_END_DATE = "2024-06-08"   # 训练集实际结束于2024-06-07
VAL_END_DATE = "2025-05-15"     # 验证集实际结束于2025-05-14
TEST_START_DATE = "2025-05-15"  # 无过渡期，测试集紧接验证集
END_DATE = "2025-11-02"         # 为包含2025-11-01，右边界设为次日

# 正式主模型。仅调试代码时可以临时改成"HGBR"。
MAIN_MODEL = "LSTM"  # LSTM / HGBR

# 模型固定参数：所有候选预处理使用相同结构，避免调参干扰。
MODEL_LOOKBACK_DAYS = 14
DEFAULT_EPOCHS = 180
DEFAULT_PATIENCE = 15
REDUCE_LR_PATIENCE = 6
BATCH_SIZE = 16
LEARNING_RATE = 5e-4
DROPOUT = 0.15
LSTM_UNITS_1 = 64
LSTM_UNITS_2 = 32
VERBOSE_FIT = 0

# 快速检查模式只用于验证代码能运行，不用于论文结果。
FAST_MODE = False
FAST_EPOCHS = 5
FAST_HGBR_ITERATIONS = 30

# E1规则开发采用固定随机种子；随机性在E4单独检验。
RULE_DEVELOPMENT_SEED = 42
MULTI_SEEDS = [42, 1234, 2024, 2025, 3407, 5101, 6203, 7319, 8423, 9539]
FORECAST_HORIZONS = [1, 3, 7]
MODEL_TYPES = ["PERSISTENCE", "SEASONAL_NAIVE", "HGBR", "GRU", "LSTM"]

# 输入窗口质量要求。
MIN_INPUT_WINDOW_COMPLETENESS = 0.80
MAX_INPUT_WINDOW_GAP_DAYS = 7

# 训练样本权重。验证集和测试集只评价真实观测目标日。
OBSERVED_WEIGHT = 1.0
SHORT_GAP_MAX = 3
SHORT_GAP_WEIGHT = 0.30
MEDIUM_GAP_MAX = 7
MEDIUM_GAP_WEIGHT = 0.10
LONG_GAP_WEIGHT = 0.0

PHYSICAL_BOUNDS = {
    "水温": (0.0, 45.0),
    "溶解氧": (0.0, 30.0),
    "总磷": (0.0, 3.0),
    "藻密度": (0.0, 3e8),
}

MAPE_THRESHOLDS = {
    "水温": 1e-6,
    "溶解氧": 1e-6,
    "总磷": 0.001,
    "藻密度": 1e5,
}

# 总磷乘1000后log1p，增强小数值的数值表达；藻密度直接log1p。
LOG_SCALE_FACTOR = {"总磷": 1000.0, "藻密度": 1.0}

# 主基准均为MinMax，无log，无时间特征。
BASELINE_IDS = {
    "水温": "WT-A",
    "溶解氧": "DO-A",
    "总磷": "TP-A",
    "藻密度": "AD-A",
}

MIN_DIRECTION_CONSISTENCY = 0.75
SIMPLE_METHOD_TOLERANCE = 0.01

# 高值阈值：填写具体数值时优先使用管理/生态阈值；None则用训练集分位数。
MANAGEMENT_EVENT_THRESHOLDS = {"总磷": None, "藻密度": None}
HIGH_EVENT_QUANTILE = 0.90
MIN_SEASON_SAMPLES = 20

# E0诊断参数：仅插值被真实观测包围且长度不超过7天的短缺失。
E0_ACF_MIN_PAIRS = 30

TARGET_UNITS = {
    "水温": r"$^\circ$C",
    "溶解氧": r"mg L$^{-1}$",
    "总磷": r"mg L$^{-1}$",
    "藻密度": r"cells L$^{-1}$",
}

# Walk-forward。数据不足的折会自动跳过。
WALK_FORWARD_FOLDS = [
    {
        "name": "Fold1_train202103_202203_val202203_202303_test202303_202403",
        "train_start": "2021-03-02", "train_end": "2022-03-02",
        "val_start": "2022-03-02", "val_end": "2023-03-02",
        "test_start": "2023-03-02", "test_end": "2024-03-02",
    },
    {
        "name": "Fold2_train202103_202303_val202303_202403_test202403_202503",
        "train_start": "2021-03-02", "train_end": "2023-03-02",
        "val_start": "2023-03-02", "val_end": "2024-03-02",
        "test_start": "2024-03-02", "test_end": "2025-03-02",
    },
    {
        "name": "Fold3_train202103_202403_val202403_202503_test202503_202511",
        "train_start": "2021-03-02", "train_end": "2024-03-02",
        "val_start": "2024-03-02", "val_end": "2025-03-02",
        "test_start": "2025-03-02", "test_end": "2025-11-02",
    },
]


# ==============================================================================
# 1. 实验配置对象与候选方案
# ==============================================================================

@dataclass(frozen=True)
class ExperimentSpec:
    exp_id: str
    target: str
    indicator_type: str
    method: str
    scaler: str = "minmax"       # minmax / standard / robust
    use_log1p: bool = False
    use_time_features: bool = False
    horizon: int = 1


def get_candidate_specs(horizon: int = 1) -> List[ExperimentSpec]:
    """主文候选设计：每个指标5组，共20组，体现尺度、log和时间因子。"""
    specs = [
        ExperimentSpec("WT-A", "水温", "连续周期型物理指标", "MinMaxScaler", "minmax"),
        ExperimentSpec("WT-B", "水温", "连续周期型物理指标", "StandardScaler", "standard"),
        ExperimentSpec("WT-C", "水温", "连续周期型物理指标", "RobustScaler", "robust"),
        ExperimentSpec("WT-D", "水温", "连续周期型物理指标", "周期特征+MinMaxScaler", "minmax", use_time_features=True),
        ExperimentSpec("WT-E", "水温", "连续周期型物理指标", "周期特征+RobustScaler", "robust", use_time_features=True),

        ExperimentSpec("DO-A", "溶解氧", "周期型生物地球化学指标", "MinMaxScaler", "minmax"),
        ExperimentSpec("DO-B", "溶解氧", "周期型生物地球化学指标", "StandardScaler", "standard"),
        ExperimentSpec("DO-C", "溶解氧", "周期型生物地球化学指标", "RobustScaler", "robust"),
        ExperimentSpec("DO-D", "溶解氧", "周期型生物地球化学指标", "周期特征+MinMaxScaler", "minmax", use_time_features=True),
        ExperimentSpec("DO-E", "溶解氧", "周期型生物地球化学指标", "周期特征+RobustScaler", "robust", use_time_features=True),

        ExperimentSpec("TP-A", "总磷", "低值突变型营养盐指标", "MinMaxScaler", "minmax"),
        ExperimentSpec("TP-B", "总磷", "低值突变型营养盐指标", "StandardScaler", "standard"),
        ExperimentSpec("TP-C", "总磷", "低值突变型营养盐指标", "RobustScaler", "robust"),
        ExperimentSpec("TP-D", "总磷", "低值突变型营养盐指标", "log1p+MinMaxScaler", "minmax", use_log1p=True),
        ExperimentSpec("TP-E", "总磷", "低值突变型营养盐指标", "log1p+RobustScaler", "robust", use_log1p=True),

        ExperimentSpec("AD-A", "藻密度", "强偏态生态响应指标", "MinMaxScaler", "minmax"),
        ExperimentSpec("AD-B", "藻密度", "强偏态生态响应指标", "StandardScaler", "standard"),
        ExperimentSpec("AD-C", "藻密度", "强偏态生态响应指标", "RobustScaler", "robust"),
        ExperimentSpec("AD-D", "藻密度", "强偏态生态响应指标", "log1p+MinMaxScaler", "minmax", use_log1p=True),
        ExperimentSpec("AD-E", "藻密度", "强偏态生态响应指标", "log1p+RobustScaler", "robust", use_log1p=True),
    ]
    return [replace(spec, horizon=int(horizon)) for spec in specs]


def spec_by_id(exp_id: str, horizon: int = 1) -> ExperimentSpec:
    for spec in get_candidate_specs(horizon):
        if spec.exp_id == exp_id:
            return spec
    raise KeyError(f"未找到实验编号：{exp_id}")


def specs_for_target(target: str, horizon: int = 1) -> List[ExperimentSpec]:
    return [spec for spec in get_candidate_specs(horizon) if spec.target == target]


def build_loso_folds(stations: List[str]) -> List[Dict[str, Any]]:
    return [
        {
            "external_station": external,
            "development_stations": [station for station in stations if station != external],
        }
        for external in stations
    ]


# ==============================================================================
# 2. 文件读取、保存和日期切分
# ==============================================================================

def ensure_dir(path: Path | str) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_csv_safely(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="gbk")


def find_time_column(df: pd.DataFrame) -> str:
    candidates = ["监测时间", "时间", "日期", "date", "Date", "datetime", "DATA"]
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"未识别时间列。可识别列名：{candidates}；实际列名：{df.columns.tolist()}")


def to_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    time_col = find_time_column(out)
    out[time_col] = pd.to_datetime(out[time_col], errors="coerce")
    out = out.dropna(subset=[time_col]).set_index(time_col).sort_index()
    out = out[~out.index.duplicated(keep="first")]
    out.index.name = "监测时间"
    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        raise TypeError("时间特征要求DatetimeIndex。")
    day_of_year = out.index.dayofyear.astype(float)
    out["dayofyear_sin"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
    out["dayofyear_cos"] = np.cos(2.0 * np.pi * day_of_year / 365.25)
    return out


def station_dir(station: str) -> Path:
    return Path(DATA_ROOT) / station


def load_station_model_data(station: str) -> pd.DataFrame:
    path = station_dir(station) / ALL_DATA_FILE
    if not path.exists():
        raise FileNotFoundError(f"缺少建模文件：{path}")
    df = add_time_features(to_datetime_index(read_csv_safely(path)))
    for target in TARGETS:
        if target in df.columns:
            df[target] = pd.to_numeric(df[target], errors="coerce")
    return df


def compute_gap_len(observed: pd.Series) -> pd.Series:
    values: List[float] = []
    current = 0
    for flag in observed.fillna(False).astype(bool).to_numpy():
        current = 0 if flag else current + 1
        values.append(float(current))
    return pd.Series(values, index=observed.index, dtype=float)


def load_station_quality(station: str, model_df: pd.DataFrame, target: str) -> pd.DataFrame:
    path = station_dir(station) / QUALITY_FILE
    observed: Optional[pd.Series] = None
    gap_len: Optional[pd.Series] = None
    if path.exists():
        q = to_datetime_index(read_csv_safely(path)).reindex(model_df.index)
        for col in [f"{target}_observed_mask", f"{target}_target_observed", f"{target}_observed"]:
            if col in q.columns:
                observed = pd.to_numeric(q[col], errors="coerce").fillna(0).astype(int).astype(bool)
                break
        for col in [f"{target}_gap_len", f"{target}_gap_length"]:
            if col in q.columns:
                gap_len = pd.to_numeric(q[col], errors="coerce")
                break
    if observed is None:
        observed = model_df[target].notna()
    if gap_len is None:
        gap_len = compute_gap_len(observed)
    return pd.DataFrame(
        {"observed": observed.astype(bool), "gap_len": gap_len.fillna(np.inf).astype(float)},
        index=model_df.index,
    )


def load_station_observed_data(station: str) -> pd.DataFrame:
    """
    读取阶段1清洗后、插补前的真实观测数据。

    优先顺序：
    1. daily_mean_after_clean_before_imputation.csv
    2. daily_mean_after_basic_clean_before_imputation.csv
    3. daily_observed_wide.csv（兼容旧版本）
    4. 使用daily_observed_gap_mask.csv从all_clean_daily_wide.csv恢复真实观测。
    """
    model_df = load_station_model_data(station)

    for filename in OBSERVED_DATA_FILE_CANDIDATES:
        observed_path = station_dir(station) / filename
        if not observed_path.exists():
            continue
        observed = to_datetime_index(read_csv_safely(observed_path)).reindex(model_df.index)
        for target in TARGETS:
            if target in observed.columns:
                observed[target] = pd.to_numeric(observed[target], errors="coerce")
        return observed

    observed = model_df[[target for target in TARGETS if target in model_df.columns]].copy()
    for target in observed.columns:
        quality = load_station_quality(station, model_df, target)
        observed.loc[~quality["observed"], target] = np.nan
    return observed


def date_based_split(index: pd.DatetimeIndex) -> pd.Series:
    labels = pd.Series("outside", index=index, dtype=object)
    start = pd.Timestamp(START_DATE)
    train_end = pd.Timestamp(TRAIN_END_DATE)
    val_end = pd.Timestamp(VAL_END_DATE)
    test_start = pd.Timestamp(TEST_START_DATE)
    end = pd.Timestamp(END_DATE)
    labels.loc[(index >= start) & (index < train_end)] = "train"
    labels.loc[(index >= train_end) & (index < val_end)] = "val"
    labels.loc[(index >= val_end) & (index < test_start)] = "transition"
    labels.loc[(index >= test_start) & (index < end)] = "test"
    return labels


def load_station_split(station: str, index: pd.DatetimeIndex) -> pd.Series:
    """
    统一按本代码顶部设置的日期切分所有站点。

    不读取阶段1生成的 daily_split_labels.csv，避免旧切分日期覆盖本次
    2021-03-02至2025-11-01、7:2:1的实验切分设置。
    """
    return date_based_split(index)


def custom_split(index: pd.DatetimeIndex, fold: Dict[str, str]) -> pd.Series:
    labels = pd.Series("outside", index=index, dtype=object)
    labels.loc[(index >= pd.Timestamp(fold["train_start"])) & (index < pd.Timestamp(fold["train_end"]))] = "train"
    labels.loc[(index >= pd.Timestamp(fold["val_start"])) & (index < pd.Timestamp(fold["val_end"]))] = "val"
    labels.loc[(index >= pd.Timestamp(fold["test_start"])) & (index < pd.Timestamp(fold["test_end"]))] = "test"
    return labels


def save_json(path: Path | str, data: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, default=str)


def load_json(path: Path | str) -> Any:
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def save_excel(path: Path | str, sheets: Dict[str, pd.DataFrame]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        wrote = False
        for sheet_name, frame in sheets.items():
            if frame is None:
                continue
            pd.DataFrame(frame).to_excel(writer, sheet_name=str(sheet_name)[:31], index=False)
            wrote = True
        if not wrote:
            pd.DataFrame({"说明": ["无结果"]}).to_excel(writer, index=False)


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if HAS_TENSORFLOW:
        tf.random.set_seed(seed)


def clear_session() -> None:
    if HAS_TENSORFLOW:
        tf.keras.backend.clear_session()
    gc.collect()

# ==============================================================================
# 3. 建模数据构造、训练和评价
# ==============================================================================

def make_scaler(name: str):
    if name == "minmax":
        return MinMaxScaler()
    if name == "standard":
        return StandardScaler()
    if name == "robust":
        return RobustScaler()
    raise ValueError(f"未知缩放器：{name}")


def sample_weights_from_quality(quality: pd.DataFrame) -> pd.Series:
    observed = quality["observed"].astype(bool)
    gap = quality["gap_len"].astype(float)
    weights = pd.Series(LONG_GAP_WEIGHT, index=quality.index, dtype=float)
    weights.loc[observed] = OBSERVED_WEIGHT
    weights.loc[(~observed) & (gap > 0) & (gap <= SHORT_GAP_MAX)] = SHORT_GAP_WEIGHT
    weights.loc[(~observed) & (gap > SHORT_GAP_MAX) & (gap <= MEDIUM_GAP_MAX)] = MEDIUM_GAP_WEIGHT
    return weights


def _window_max_gap(flags: np.ndarray) -> int:
    longest = current = 0
    for flag in flags:
        current = 0 if bool(flag) else current + 1
        longest = max(longest, current)
    return longest


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & (np.abs(y_true) > threshold)
    if not mask.any():
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target: str,
    train_observed: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[finite]
    y_pred = y_pred[finite]
    if len(y_true) == 0:
        return {"RMSE": np.nan, "MAE": np.nan, "R2": np.nan, "MAPE": np.nan, "nRMSE_IQR": np.nan, "MASE": np.nan}

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else np.nan
    iqr = float(np.subtract(*np.percentile(y_true, [75, 25])))
    nrmse_iqr = rmse / iqr if iqr > 0 else np.nan
    mase = np.nan
    if train_observed is not None:
        train_observed = np.asarray(train_observed, dtype=float)
        train_observed = train_observed[np.isfinite(train_observed)]
        if len(train_observed) > 1:
            denominator = float(np.mean(np.abs(np.diff(train_observed))))
            mase = mae / denominator if denominator > 0 else np.nan
    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "MAPE": safe_mape(y_true, y_pred, MAPE_THRESHOLDS[target]),
        "nRMSE_IQR": nrmse_iqr,
        "MASE": mase,
    }


def build_dataset(
    station: str,
    spec: ExperimentSpec,
    split: Optional[pd.Series] = None,
    model_df_override: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    构建连续日尺度序列。

    主实验直接使用阶段1的all_clean_daily_wide.csv；
    Walk-forward可传入按该折训练期重新拟合插补先验后的model_df_override。
    """
    df = (
        load_station_model_data(station)
        if model_df_override is None
        else add_time_features(model_df_override.copy().sort_index())
    )
    if spec.target not in df.columns:
        raise ValueError(f"{station}缺少指标列：{spec.target}")
    quality = load_station_quality(station, df, spec.target)
    split = load_station_split(station, df.index) if split is None else split.reindex(df.index).fillna("outside")
    train_mask = split.eq("train")

    low, high = PHYSICAL_BOUNDS[spec.target]
    raw = pd.to_numeric(df[spec.target], errors="coerce").clip(lower=low, upper=high)
    if raw.loc[train_mask].notna().sum() < 30:
        raise ValueError(f"{station}-{spec.target}训练期有效建模值不足30天。")
    if raw.isna().any():
        raise ValueError(
            f"{station}-{spec.target}的{ALL_DATA_FILE}仍含缺失值。"
            "请先检查阶段1因果插补结果；阶段2不再重复插补。"
        )

    factor = LOG_SCALE_FACTOR.get(spec.target, 1.0) if spec.use_log1p else 1.0
    transformed_level = np.log1p(raw.clip(lower=0) * factor) if spec.use_log1p else raw.copy()
    features = pd.DataFrame(
        {"level": transformed_level, "diff1": transformed_level.diff().fillna(0.0)},
        index=df.index,
    )
    if spec.use_time_features:
        features[["dayofyear_sin", "dayofyear_cos"]] = df[["dayofyear_sin", "dayofyear_cos"]]

    target_diff = transformed_level.diff(spec.horizon)
    feature_scaler = make_scaler(spec.scaler)
    feature_scaler.fit(features.loc[train_mask])
    x_all = feature_scaler.transform(features)

    y_train = target_diff.loc[train_mask].dropna().to_numpy().reshape(-1, 1)
    if len(y_train) < 20:
        raise ValueError(f"{station}-{spec.target}训练期目标差分样本不足20。")
    y_scaler = make_scaler(spec.scaler)
    y_scaler.fit(y_train)
    y_all = np.full(len(df), np.nan, dtype=float)
    valid_y = target_diff.notna()
    y_all[valid_y.to_numpy()] = y_scaler.transform(
        target_diff.loc[valid_y].to_numpy().reshape(-1, 1)
    ).ravel()

    weights = sample_weights_from_quality(quality)
    stages: Dict[str, Dict[str, list]] = {
        stage: {"X": [], "y": [], "date": [], "input_last_date": [], "base_z": [], "true": [], "weight": [], "gap_len": []}
        for stage in ["train", "val", "test"]
    }

    n = len(df)
    max_start = n - MODEL_LOOKBACK_DAYS - spec.horizon + 1
    for start_pos in range(max(0, max_start)):
        input_end = start_pos + MODEL_LOOKBACK_DAYS - 1
        target_pos = input_end + spec.horizon
        stage = split.iloc[target_pos]
        if stage not in stages or not np.isfinite(y_all[target_pos]):
            continue

        input_observed = quality["observed"].iloc[start_pos:input_end + 1].to_numpy(dtype=bool)
        completeness = float(input_observed.mean())
        max_gap = _window_max_gap(input_observed)
        if completeness < MIN_INPUT_WINDOW_COMPLETENESS or max_gap > MAX_INPUT_WINDOW_GAP_DAYS:
            continue

        target_is_observed = bool(quality["observed"].iloc[target_pos])
        # 验证和测试只使用真实观测目标日；训练允许插补目标并使用较低权重。
        if stage in {"val", "test"} and not target_is_observed:
            continue
        weight = float(weights.iloc[target_pos])
        if stage == "train" and weight <= 0:
            continue

        stages[stage]["X"].append(x_all[start_pos:input_end + 1])
        stages[stage]["y"].append(y_all[target_pos])
        stages[stage]["date"].append(df.index[target_pos])
        stages[stage]["input_last_date"].append(df.index[input_end])
        stages[stage]["base_z"].append(float(transformed_level.iloc[input_end]))
        stages[stage]["true"].append(float(raw.iloc[target_pos]))
        stages[stage]["weight"].append(weight)
        stages[stage]["gap_len"].append(float(quality["gap_len"].iloc[target_pos]))

    for stage_data in stages.values():
        stage_data["X"] = np.asarray(stage_data["X"], dtype=float)
        stage_data["y"] = np.asarray(stage_data["y"], dtype=float)
        stage_data["base_z"] = np.asarray(stage_data["base_z"], dtype=float)
        stage_data["true"] = np.asarray(stage_data["true"], dtype=float)
        stage_data["weight"] = np.asarray(stage_data["weight"], dtype=float)
        stage_data["gap_len"] = np.asarray(stage_data["gap_len"], dtype=float)

    observed_data = load_station_observed_data(station)
    train_observed = pd.to_numeric(
        observed_data.loc[train_mask.reindex(observed_data.index).fillna(False), spec.target],
        errors="coerce",
    ).dropna().to_numpy()

    return {
        "station": station,
        "spec": spec,
        "df": df,
        "raw": raw,
        "quality": quality,
        "split": split,
        "stages": stages,
        "y_scaler": y_scaler,
        "log_factor": factor,
        "train_observed": train_observed,
    }


def build_dl_model(input_shape: Tuple[int, int], model_type: str):
    if not HAS_TENSORFLOW:
        raise ImportError("当前环境未安装TensorFlow。请在PyCharm Terminal运行：pip install tensorflow")
    model_type = model_type.upper()
    if model_type == "GRU":
        recurrent_1 = GRU(LSTM_UNITS_1, return_sequences=True, input_shape=input_shape)
        recurrent_2 = GRU(LSTM_UNITS_2)
    else:
        recurrent_1 = LSTM(LSTM_UNITS_1, return_sequences=True, input_shape=input_shape)
        recurrent_2 = LSTM(LSTM_UNITS_2)
    model = Sequential([
        recurrent_1,
        Dropout(DROPOUT),
        recurrent_2,
        Dropout(DROPOUT),
        Dense(1),
    ])
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), loss="mse")
    return model


def inverse_prediction(
    pred_scaled: np.ndarray,
    base_z: np.ndarray,
    spec: ExperimentSpec,
    y_scaler,
    factor: float,
) -> np.ndarray:
    pred_diff = y_scaler.inverse_transform(np.asarray(pred_scaled).reshape(-1, 1)).ravel()
    pred_level = base_z + pred_diff
    if spec.use_log1p:
        return np.expm1(pred_level) / factor
    return pred_level


def run_experiment(
    station: str,
    spec: ExperimentSpec,
    seed: int = 42,
    model_type: str = "LSTM",
    evaluation_stage: str = "val",
    split: Optional[pd.Series] = None,
    return_predictions: bool = False,
    model_df_override: Optional[pd.DataFrame] = None,
) -> Tuple[Dict[str, Any], Optional[pd.DataFrame]]:
    """统一训练和评价接口。E1只能传evaluation_stage='val'；E2以后才用test。"""
    if evaluation_stage not in {"val", "test"}:
        raise ValueError("evaluation_stage仅支持'val'或'test'。")
    set_seed(seed)
    data = build_dataset(
        station,
        spec,
        split,
        model_df_override=model_df_override,
    )
    train = data["stages"]["train"]
    val = data["stages"]["val"]
    evaluate = data["stages"][evaluation_stage]
    if len(train["X"]) < 30 or len(val["X"]) < 5 or len(evaluate["X"]) < 5:
        raise ValueError(
            f"样本不足：train={len(train['X'])}, val={len(val['X'])}, "
            f"{evaluation_stage}={len(evaluate['X'])}"
        )

    model_type = model_type.upper()
    train_start_time = time.perf_counter()
    parameter_count: Any = np.nan
    epochs_used: Any = np.nan

    if model_type == "PERSISTENCE":
        pred_original = np.asarray([
            data["raw"].asof(pd.Timestamp(date) - pd.Timedelta(days=spec.horizon))
            for date in evaluate["date"]
        ], dtype=float)
        parameter_count = 0
        epochs_used = 0
    elif model_type == "SEASONAL_NAIVE":
        pred_original = np.asarray([
            data["raw"].asof(pd.Timestamp(date) - pd.Timedelta(days=365))
            for date in evaluate["date"]
        ], dtype=float)
        missing = ~np.isfinite(pred_original)
        if missing.any():
            fallback_dates = np.asarray(evaluate["date"], dtype=object)[missing]
            pred_original[missing] = np.asarray([
                data["raw"].asof(pd.Timestamp(date) - pd.Timedelta(days=spec.horizon))
                for date in fallback_dates
            ], dtype=float)
        parameter_count = 0
        epochs_used = 0
    elif model_type == "HGBR":
        iterations = FAST_HGBR_ITERATIONS if FAST_MODE else 300
        model = HistGradientBoostingRegressor(
            max_iter=iterations,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=0.1,
            random_state=seed,
        )
        x_train = train["X"].reshape(len(train["X"]), -1)
        x_eval = evaluate["X"].reshape(len(evaluate["X"]), -1)
        model.fit(x_train, train["y"], sample_weight=train["weight"])
        pred_scaled = model.predict(x_eval)
        pred_original = inverse_prediction(
            pred_scaled, evaluate["base_z"], spec, data["y_scaler"], data["log_factor"]
        )
    elif model_type in {"LSTM", "GRU"}:
        clear_session()
        model = build_dl_model((train["X"].shape[1], train["X"].shape[2]), model_type)
        epochs = FAST_EPOCHS if FAST_MODE else DEFAULT_EPOCHS
        history = model.fit(
            train["X"],
            train["y"],
            sample_weight=train["weight"],
            validation_data=(val["X"], val["y"]),
            epochs=epochs,
            batch_size=BATCH_SIZE,
            shuffle=False,
            verbose=VERBOSE_FIT,
            callbacks=[
                EarlyStopping(
                    monitor="val_loss", patience=DEFAULT_PATIENCE,
                    restore_best_weights=True, verbose=0,
                ),
                ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=REDUCE_LR_PATIENCE,
                    min_lr=1e-6, verbose=0,
                ),
            ],
        )
        pred_scaled = model.predict(evaluate["X"], verbose=0).ravel()
        pred_original = inverse_prediction(
            pred_scaled, evaluate["base_z"], spec, data["y_scaler"], data["log_factor"]
        )
        parameter_count = int(model.count_params())
        epochs_used = len(history.history.get("loss", []))
    else:
        raise ValueError(f"未知模型类型：{model_type}")

    fit_predict_seconds = time.perf_counter() - train_start_time
    low, high = PHYSICAL_BOUNDS[spec.target]
    pred_original = np.clip(pred_original, low, high)
    true = evaluate["true"]
    metrics = regression_metrics(true, pred_original, spec.target, data["train_observed"])
    prefix = "Val" if evaluation_stage == "val" else "Test"

    result: Dict[str, Any] = {
        "站点": station,
        "指标": spec.target,
        "指标类型": spec.indicator_type,
        "实验编号": spec.exp_id,
        "方法": spec.method,
        "缩放方式": spec.scaler,
        "是否log1p": spec.use_log1p,
        "是否周期特征": spec.use_time_features,
        "模型": model_type,
        "预测步长/d": spec.horizon,
        "随机种子": seed,
        "评价阶段": evaluation_stage,
        "训练样本数": len(train["X"]),
        "验证样本数": len(val["X"]),
        "评价样本数": len(evaluate["X"]),
        "训练预测总耗时/s": fit_predict_seconds,
        "参数量": parameter_count,
        "训练轮数": epochs_used,
    }
    result.update({f"{prefix}_{key}": value for key, value in metrics.items()})

    prediction_df: Optional[pd.DataFrame] = None
    if return_predictions:
        prediction_df = pd.DataFrame({
            "日期": pd.to_datetime(evaluate["date"]),
            "输入窗口末日": pd.to_datetime(evaluate["input_last_date"]),
            "站点": station,
            "指标": spec.target,
            "实验编号": spec.exp_id,
            "方法": spec.method,
            "模型": model_type,
            "预测步长/d": spec.horizon,
            "真实值": true,
            "预测值": pred_original,
            "绝对误差": np.abs(true - pred_original),
            "平方误差": (true - pred_original) ** 2,
            "目标日gap_len": evaluate["gap_len"],
        })
    clear_session()
    return result, prediction_df


def relative_improvement(baseline: float, proposed: float) -> float:
    if not np.isfinite(baseline) or baseline == 0 or not np.isfinite(proposed):
        return np.nan
    return float((baseline - proposed) / baseline * 100.0)


def method_complexity(exp_id: str) -> int:
    spec = spec_by_id(exp_id)
    scaler_complexity = {"minmax": 0, "standard": 1, "robust": 1}[spec.scaler]
    return scaler_complexity + 2 * int(spec.use_log1p) + 2 * int(spec.use_time_features)


def select_locked_rule(
    validation_results: pd.DataFrame,
    target: str,
    baseline_id: str,
    min_consistency: float = 0.75,
) -> Dict[str, Any]:
    """只根据开发站点验证集选择规则，绝不读取外部站点测试结果。"""
    data = validation_results[validation_results["指标"].eq(target)].copy()
    required = {"站点", "实验编号", "Val_RMSE", "Val_MAE", "Val_R2"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"验证结果缺少列：{sorted(missing)}")
    if data.empty:
        raise ValueError(f"没有{target}的开发站点验证结果。")

    data["RMSE_rank"] = data.groupby("站点")["Val_RMSE"].rank(ascending=True, method="average")
    data["MAE_rank"] = data.groupby("站点")["Val_MAE"].rank(ascending=True, method="average")
    data["R2_rank"] = data.groupby("站点")["Val_R2"].rank(ascending=False, method="average")
    data["综合分数"] = 0.5 * data["RMSE_rank"] + 0.3 * data["MAE_rank"] + 0.2 * data["R2_rank"]

    baseline = data[data["实验编号"].eq(baseline_id)].set_index("站点")["Val_RMSE"]
    if baseline.empty:
        raise ValueError(f"缺少基准实验{baseline_id}。")

    rows: List[Dict[str, Any]] = []
    for exp_id, group in data.groupby("实验编号"):
        paired = group.set_index("站点")[["Val_RMSE"]].join(
            baseline.rename("Baseline_RMSE"), how="inner"
        )
        consistency = float((paired["Val_RMSE"] < paired["Baseline_RMSE"]).mean()) if len(paired) else 0.0
        rows.append({
            "实验编号": exp_id,
            "方法": str(group["方法"].iloc[0]) if "方法" in group.columns else exp_id,
            "开发站点数": int(group["站点"].nunique()),
            "平均综合分数": float(group["综合分数"].mean()),
            "平均Val_RMSE": float(group["Val_RMSE"].mean()),
            "平均Val_MAE": float(group["Val_MAE"].mean()),
            "平均Val_R2": float(group["Val_R2"].mean()),
            "方向一致率": consistency,
            "复杂度": method_complexity(exp_id),
        })
    summary = pd.DataFrame(rows).sort_values(["平均综合分数", "平均Val_RMSE"])

    eligible = summary[
        (summary["实验编号"].eq(baseline_id))
        | (summary["方向一致率"] >= min_consistency)
    ].copy()
    if eligible.empty:
        eligible = summary[summary["实验编号"].eq(baseline_id)].copy()

    best_score = float(eligible["平均综合分数"].min())
    score_candidates = eligible[eligible["平均综合分数"] <= best_score + 1e-12].copy()
    selected = score_candidates.sort_values(["平均Val_RMSE", "复杂度"]).iloc[0]

    # 与最小RMSE候选差异小于1%时优先简单方案。
    best_rmse = float(eligible["平均Val_RMSE"].min())
    near = eligible[eligible["平均Val_RMSE"] <= best_rmse * (1.0 + SIMPLE_METHOD_TOLERANCE)].copy()
    if not near.empty:
        selected = near.sort_values(["复杂度", "平均综合分数", "平均Val_RMSE"]).iloc[0]

    result = selected.to_dict()
    result["选择依据"] = "开发站点验证集综合排名；RMSE权重0.5、MAE权重0.3、R2权重0.2"
    result["一致率要求"] = min_consistency
    result["测试集参与选规则"] = False
    return result


def fit_high_event_threshold(train_series: pd.Series, quantile: float = 0.90) -> float:
    series = pd.to_numeric(train_series, errors="coerce").dropna()
    if len(series) < 20:
        raise ValueError("训练期真实观测不足20，无法拟合高值阈值。")
    return float(series.quantile(quantile))



# ==============================================================================
# 拆分脚本公共校验与前序结果读取
# ==============================================================================

def validate_basic_configuration(require_tensorflow: bool = False) -> None:
    """检查阶段1目录、必要文件、日期边界及可选TensorFlow依赖。"""
    if not Path(DATA_ROOT).exists():
        raise FileNotFoundError(
            f"DATA_ROOT不存在：{DATA_ROOT}\n"
            "请在ei_common.py顶部修改阶段1输出目录。"
        )

    missing_stations = [station for station in RUN_STATIONS if not station_dir(station).exists()]
    if missing_stations:
        raise FileNotFoundError(f"以下站点文件夹不存在：{missing_stations}")

    missing_files: List[str] = []
    for station in RUN_STATIONS:
        for path in [station_dir(station) / ALL_DATA_FILE, station_dir(station) / QUALITY_FILE]:
            if not path.exists():
                missing_files.append(str(path))
    if missing_files:
        raise FileNotFoundError("以下阶段1必要输出文件不存在：\n" + "\n".join(missing_files))

    start = pd.Timestamp(START_DATE)
    train_end = pd.Timestamp(TRAIN_END_DATE)
    val_end = pd.Timestamp(VAL_END_DATE)
    test_start = pd.Timestamp(TEST_START_DATE)
    end = pd.Timestamp(END_DATE)
    if not (start < train_end < val_end <= test_start < end):
        raise ValueError(
            "日期必须满足 START_DATE < TRAIN_END_DATE < "
            "VAL_END_DATE <= TEST_START_DATE < END_DATE。"
        )

    if require_tensorflow and MAIN_MODEL.upper() in {"LSTM", "GRU"} and not HAS_TENSORFLOW:
        raise ImportError(
            "当前实验使用LSTM/GRU，但未安装TensorFlow。"
            "请在PyCharm Terminal运行：pip install tensorflow"
        )


def require_output_file(relative_path: str | Path, prerequisite: str) -> Path:
    """返回已存在的前序实验结果；不存在时给出明确运行顺序提示。"""
    path = Path(OUTPUT_ROOT) / Path(relative_path)
    if not path.exists():
        raise FileNotFoundError(
            f"缺少前序结果：{path}\n请先单独运行 {prerequisite}。"
        )
    return path


def load_e1_results_file() -> pd.DataFrame:
    path = require_output_file(
        Path("E1_候选预处理因子消融") / "E1_验证集单次结果.csv",
        "E1_candidate_validation.py",
    )
    return read_csv_safely(path)


def load_locked_rules_file() -> Dict[str, Any]:
    path = LOCKED_RULES
    if not path.is_file():
        raise FileNotFoundError(f"Missing E2 rules: {path}. Run E2 first or set WQ_RULE_JSON explicitly.")
    rules = load_json(path)
    if not bool(rules.get("locked")):
        raise ValueError("E2规则文件未标记locked=true。")
    return rules
