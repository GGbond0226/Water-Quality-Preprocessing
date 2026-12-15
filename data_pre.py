# -*- coding: utf-8 -*-
"""
阶段1：白洋淀五站点四类代表性指标日尺度预处理（一体化脚本）

适配论文题目：
Generalizability Assessment of Feature Scaling and Data Transformation Strategies in Water Quality Forecasting

本脚本的核心输出分为两类：
1. 论文统计与图表数据：
   - daily_mean_after_basic_clean_before_imputation.csv / .xlsx
   - 表2_代表性指标统计特征.csv / .xlsx（EI主文建议字段）
   - 补充表_代表性指标完整统计特征.csv / .xlsx
   - 表3_候选预处理因素设计.csv / .xlsx

2. 预测建模数据：
   - daily_mean_after_clean_before_imputation.csv / .xlsx
   - daily_observed_gap_mask.csv
   - model_window_quality_14d.csv / .xlsx
   - train_clean.csv / val_clean.csv / test_clean.csv（transition文件仅作兼容性空表保留）
   - all_clean_daily_wide.csv / .xlsx

处理流程：
原始 4 h 数据
→ 时间列解析
→ 维护/校准/故障/停运记录置空
→ 数值型转换
→ 负值和超物理范围值置为 NaN
→ 日均值重构，至少 3 个有效观测点
→ 导出清洗后插补前数据，用于统计与建模
→ 按预先确定的固定日期切分训练集、验证集和测试集
→ 本次7:2:1切分不设置单独过渡恢复期
→ 训练集拟合异常阈值、季节基线和变化上限
→ 记录清洗剔除数量与训练集Q90高值保留率
→ 无未来泄露插补
→ 构建日尺度建模宽表并生成五站点长表汇总
"""

import os
from paths import RAW_BAI, PROCESSED_DIR
import re
import sys
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from scipy.stats import shapiro

warnings.filterwarnings("once", category=FutureWarning)


# ==============================================================================
# 0. 全局配置区
# ==============================================================================
RAW_FILE = str(RAW_BAI)
OUTPUT_DIR = str(PROCESSED_DIR)

STATION_COL = "断面名称"
TARGET_STATIONS = ["采蒲台", "光淀张庄", "南刘庄", "圈头", "烧车淀"]

TIME_COL = "监测时间"
STATUS_COL = "站点情况"
DAILY_FREQ = "D"

# 实验总体区间，左闭右开：[START_DATE, END_DATE)
# 实际包含 2021-03-02 至 2025-11-01，共1706个自然日。
START_DATE = "2021-03-02"
END_DATE = "2025-11-02"

# 固定日历切分，按时间顺序近似7:2:1划分，五个站点使用完全一致的日期边界。
# 训练集：[2021-03-02, 2024-06-08)，实际1194天，约69.99%。
# 验证集：[2024-06-08, 2025-05-15)，实际341天，约19.99%。
# 测试集：[2025-05-15, 2025-11-02)，实际171天，约10.02%。
# 本次不设置单独过渡恢复期，因此VAL_END_DATE与TEST_START_DATE相同。
TRAIN_END_DATE = "2024-06-08"   # 训练集结束边界，不包含该日
VAL_END_DATE = "2025-05-15"     # 验证集结束边界，不包含该日
TEST_START_DATE = "2025-05-15"  # 测试集开始日期，包含该日

# 模型样本质量标记参数。此处只生成标记，不在清洗阶段直接删除日期。
MODEL_LOOKBACK_DAYS = 14
MIN_INPUT_WINDOW_COMPLETENESS = 0.80
MAX_INPUT_WINDOW_GAP_DAYS = 7

# 仅保留论文四类代表性指标。
ALL_TARGETS = ["水温", "溶解氧", "总磷", "藻密度"]

# 传感器连续性指标，用于死机检测。
GROUP_A_SENSOR = ["水温", "溶解氧"]

# 右偏/长尾指标：异常阈值、季节基线、插补时在 log1p 空间处理。
GROUP_B_SKEWED_CLEANING = ["总磷", "藻密度"]

# 物理边界：总磷、藻密度放宽，避免删除真实极端事件。
PHYSICAL_BOUNDS = {
    "水温": (0.0, 45.0),
    "溶解氧": (0.0, 30.0),
    "总磷": (0.0, 3.0),
    "藻密度": (0.0, 3e8),
}

# 日均值质量控制：4 h 数据一天理论约 6 个点，默认至少 3 个有效点才计算日均值。
MIN_OBS_PER_DAY = 3

SHORT_GAP_DAYS = 3
LONG_GAP_DAYS = 7
SHORT_GAP_POINTS = SHORT_GAP_DAYS
LONG_GAP_POINTS = LONG_GAP_DAYS

DEAD_SENSOR_WINDOW_DAYS = 4
# 连续低变幅阈值为固定质量控制规则，不从验证集或测试集拟合。
DEAD_SENSOR_RANGE_EPS_MAP = {
    "水温": 0.05,
    "溶解氧": 0.02,
}
DEAD_SENSOR_MAX_UNIQUE_VALUES = 2

# 低于检出限数据规则：如“<0.01”按检出限一半0.005处理；
# “未检出”等未提供数值检出限的文本按缺失值处理。
BELOW_DETECTION_LIMIT_POLICY = "half"
NON_DETECT_WITHOUT_LIMIT_POLICY = "missing"

# 多站点主实验采用固定日历切分，不允许静默回退到比例切分。
USE_FIXED_DATE_SPLIT = True
HIGH_VALUE_REFERENCE_QUANTILE = 0.90

SHORT_BASE_WEIGHT_NORMAL = 0.15
SHORT_BASE_WEIGHT_SKEWED = 0.25
MEDIUM_BASE_WEIGHT_START = 0.35
MEDIUM_BASE_WEIGHT_END = 0.90

RESET_DIFF_AT_SPLIT_START = True
MISSING_RATE_WARN_THRESHOLD = 0.60

# 论文统计表中的数据类型。
DATA_TYPE_MAP = {
    "水温": "连续周期型物理指标",
    "溶解氧": "周期型生物地球化学指标",
    "总磷": "低值突变型营养盐指标",
    "藻密度": "强偏态生态响应指标",
}

# 论文表3：候选预处理因素设计。这里不写最终推荐策略，避免结果倒推。
CANDIDATE_PREPROCESS_FACTOR_MAP = {
    "水温": {
        "指标类型": "连续周期型物理指标",
        "候选处理因素": "尺度缩放、周期特征",
        "基准方案": "MinMaxScaler",
    },
    "溶解氧": {
        "指标类型": "周期型生物地球化学指标",
        "候选处理因素": "周期特征、稳健缩放",
        "基准方案": "MinMaxScaler",
    },
    "总磷": {
        "指标类型": "低值突变型营养盐指标",
        "候选处理因素": "log1p变换、稳健缩放",
        "基准方案": "MinMaxScaler",
    },
    "藻密度": {
        "指标类型": "强偏态生态响应指标",
        "候选处理因素": "log1p变换、稳健缩放",
        "基准方案": "MinMaxScaler",
    },
}


# ==============================================================================
# 1. 通用工具函数
# ==============================================================================


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def export_csv(df: pd.DataFrame, path: str) -> None:
    df.reset_index().to_csv(path, index=False, encoding="utf-8-sig")


def export_excel(df: pd.DataFrame, path: str) -> None:
    df.reset_index().to_excel(path, index=False)


def save_plain_table(df: pd.DataFrame, csv_path: str, excel_path: str) -> None:
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    df.to_excel(excel_path, index=False)


def _normalize_measurement_text(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    text = text.str.replace(",", "", regex=False)
    text = text.str.replace("＜", "<", regex=False)
    text = text.str.replace("≤", "<=", regex=False)
    text = text.str.replace("小于等于", "<=", regex=False)
    text = text.str.replace("小于", "<", regex=False)
    return text


def parse_numeric_series(series: pd.Series) -> pd.Series:
    """将监测值转为数值，并显式处理低于检出限记录。

    规则：
    - 纯数值或普通数值文本直接转换；
    - ``<x``、``<=x``、``≤x`` 默认替换为 ``x/2``；
    - “未检出”等未提供数值检出限的记录置为缺失；
    - 其他无法定量化记录置为缺失。
    """
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    text = _normalize_measurement_text(series)
    exact_missing_tokens = {
        "", "--", "—", "-", "未检出", "无", "nan", "NaN", "None",
        "null", "NULL", "ND", "N.D.", "低于检出限",
    }
    exact_missing = text.isin(exact_missing_tokens) | text.isna()
    extracted = text.str.extract(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", expand=False)
    values = pd.to_numeric(extracted, errors="coerce")
    starts_with_limit_symbol = text.str.match(
        r"^\s*<=?\s*[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", na=False
    )
    numeric_nondetect = (
        text.str.contains(r"未检出|低于检出限", na=False, regex=True)
        & values.notna()
    )
    below_limit = starts_with_limit_symbol | numeric_nondetect

    if BELOW_DETECTION_LIMIT_POLICY == "half":
        values.loc[below_limit] = values.loc[below_limit] / 2.0
    elif BELOW_DETECTION_LIMIT_POLICY == "limit":
        pass
    elif BELOW_DETECTION_LIMIT_POLICY == "missing":
        values.loc[below_limit] = np.nan
    else:
        raise ValueError("BELOW_DETECTION_LIMIT_POLICY仅支持 'half'、'limit' 或 'missing'。")

    if NON_DETECT_WITHOUT_LIMIT_POLICY == "missing":
        values.loc[exact_missing] = np.nan
    else:
        raise ValueError("NON_DETECT_WITHOUT_LIMIT_POLICY当前仅支持 'missing'。")
    return values.astype(float)


def make_detection_limit_report(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """统计各站点各指标的低于检出限及无数值未检出记录。"""
    rows: List[Dict[str, Any]] = []
    stations = (
        df[STATION_COL].astype("string").str.strip()
        if STATION_COL in df.columns
        else pd.Series("全部数据", index=df.index, dtype="string")
    )
    for station_name in stations.dropna().unique().tolist():
        station_mask = stations == station_name
        for col in cols:
            if col not in df.columns:
                continue
            text = _normalize_measurement_text(df.loc[station_mask, col])
            starts_with_limit_symbol = text.str.match(
                r"^\s*<=?\s*[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", na=False
            )
            nondetect_words = text.str.contains(
                r"未检出|低于检出限|^ND$|^N\.D\.$", case=False, na=False, regex=True
            )
            has_numeric = text.str.contains(
                r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", na=False, regex=True
            )
            below_limit = starts_with_limit_symbol | (nondetect_words & has_numeric)
            rows.append({
                "站点": str(station_name),
                "指标": col,
                "低于检出限数值记录数": int(below_limit.sum()),
                "未检出无数值记录数": int((nondetect_words & ~has_numeric).sum()),
                "低于检出限处理规则": (
                    "检出限一半" if BELOW_DETECTION_LIMIT_POLICY == "half"
                    else BELOW_DETECTION_LIMIT_POLICY
                ),
                "无数值未检出处理规则": "置为缺失",
            })
    return pd.DataFrame(rows)


def compute_gap_len_from_observed(observed_bool_series: pd.Series) -> pd.Series:
    observed_bool_series = pd.Series(observed_bool_series).fillna(False).astype(bool)
    gap_values = []
    current_gap = 0
    for is_observed in observed_bool_series.values:
        if is_observed:
            current_gap = 0
        else:
            current_gap += 1
        gap_values.append(current_gap)
    return pd.Series(gap_values, index=observed_bool_series.index, dtype=float)


def normalize_station_names(df: pd.DataFrame) -> pd.DataFrame:
    """规范断面名称，避免首尾空格导致目标站点无法匹配。"""
    if STATION_COL not in df.columns:
        raise KeyError(f"未找到断面列 '{STATION_COL}'，当前表头为：{df.columns.tolist()}")
    out = df.copy()
    out[STATION_COL] = out[STATION_COL].astype("string").str.strip()
    out.loc[out[STATION_COL].isin(["", "nan", "None", "<NA>"]), STATION_COL] = pd.NA
    return out


def validate_target_stations(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """按配置顺序返回已识别和缺失的目标站点。"""
    if STATION_COL not in df.columns:
        raise KeyError(f"未找到断面列 '{STATION_COL}'。")
    present = set(df[STATION_COL].dropna().astype(str).str.strip())
    available = [station for station in TARGET_STATIONS if station in present]
    missing = [station for station in TARGET_STATIONS if station not in present]
    return available, missing


def select_station_frame(df: pd.DataFrame, station_name: str) -> pd.DataFrame:
    """严格按断面名称筛选，保证不同站点的数据不会混合。"""
    if STATION_COL not in df.columns:
        raise KeyError(f"未找到断面列 '{STATION_COL}'。")
    station = str(station_name).strip()
    out = df.loc[df[STATION_COL].astype("string").str.strip() == station].copy()
    return out.sort_values(TIME_COL).reset_index(drop=True) if TIME_COL in out.columns else out.reset_index(drop=True)


def sanitize_folder_name(name: str) -> str:
    """生成适用于 Windows 的站点文件夹名称。"""
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", str(name).strip())
    return cleaned.rstrip(". ") or "unnamed_station"


def trim_all_empty_edges(
    daily_mean: pd.DataFrame,
    daily_count: pd.DataFrame,
    cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """删除四指标全部为空的首尾日期，但保留有效期内部的完整缺失日期。"""
    use_cols = [col for col in cols if col in daily_mean.columns]
    if not use_cols:
        raise ValueError("没有可用于判断有效期的指标列。")
    any_observed = daily_mean[use_cols].notna().any(axis=1)
    if not bool(any_observed.any()):
        raise ValueError("该站点在指定时间范围内四类指标均无有效日尺度观测。")
    first_valid = any_observed[any_observed].index[0]
    last_valid = any_observed[any_observed].index[-1]
    trimmed_mean = daily_mean.loc[first_valid:last_valid].copy()
    trimmed_count = daily_count.reindex(trimmed_mean.index).fillna(0).astype(int)
    trimmed_mean.index.name = TIME_COL
    trimmed_count.index.name = TIME_COL
    return trimmed_mean, trimmed_count


# ==============================================================================
# 2. 原始数据读取、基础清洗、统一到日尺度
# ==============================================================================
def read_raw_data(raw_file: str) -> Tuple[pd.DataFrame, List[str]]:
    if not os.path.exists(raw_file):
        raise FileNotFoundError(f"找不到原始文件: {raw_file}")

    print("【1/11】正在读取原始数据...")
    suffix = os.path.splitext(raw_file)[1].lower()
    if suffix in [".xlsx", ".xls"]:
        df = pd.read_excel(raw_file)
    elif suffix == ".csv":
        try:
            df = pd.read_csv(raw_file, encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(raw_file, encoding="gbk")
    else:
        raise ValueError("原始文件格式不支持，请使用 .xlsx、.xls 或 .csv。")

    df.columns = df.columns.astype(str).str.strip()

    if TIME_COL not in df.columns:
        raise KeyError(f"未找到时间列 '{TIME_COL}'，当前表头为：{df.columns.tolist()}")
    if STATION_COL not in df.columns:
        raise KeyError(f"未找到断面列 '{STATION_COL}'，当前表头为：{df.columns.tolist()}")

    df = normalize_station_names(df)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
    bad_time_count = int(df[TIME_COL].isna().sum())
    if bad_time_count > 0:
        print(f"⚠️ 时间解析失败 {bad_time_count} 条，已删除这些记录。")
        df = df.dropna(subset=[TIME_COL])

    existing_cols = [col for col in ALL_TARGETS if col in df.columns]
    missing_cols = [col for col in ALL_TARGETS if col not in df.columns]

    if not existing_cols:
        raise ValueError("未找到任何四类代表性指标列，请检查 Excel 表头。")
    if missing_cols:
        print(f"⚠️ 以下四类指标在原始表中不存在，将跳过：{missing_cols}")

    detection_limit_report = make_detection_limit_report(df, existing_cols)
    for col in existing_cols:
        df[col] = parse_numeric_series(df[col])

    df = df.sort_values(TIME_COL).reset_index(drop=True)
    df.attrs["detection_limit_report_records"] = detection_limit_report.to_dict(orient="records")
    return df, existing_cols


def apply_maintenance_rule(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    if STATUS_COL in out.columns:
        maintenance_mask = out[STATUS_COL].astype("string").str.contains("维护|校准|故障|停运", na=False)
        out.loc[maintenance_mask, cols] = np.nan
        print(f"🛠️ 已将 {int(maintenance_mask.sum())} 条维护/校准/故障/停运记录的指标值标记为空值。")
    else:
        print(f"⚠️ 未找到名为 '{STATUS_COL}' 的列，跳过状态处理。")
    return out


def filter_time_range(df: pd.DataFrame) -> pd.DataFrame:
    start = pd.to_datetime(START_DATE)
    end = pd.to_datetime(END_DATE)
    mask = (df[TIME_COL] >= start) & (df[TIME_COL] < end)
    out = df.loc[mask].copy()
    if out.empty:
        raise ValueError(f"筛选时间区间 [{START_DATE}, {END_DATE}) 后没有数据，请检查日期范围。")
    return out


def apply_negative_invalid_rule(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """将 -1 等负值统一视为无效值。"""
    out = df.copy()
    for col in cols:
        invalid_count = int((out[col] < 0).sum())
        out.loc[out[col] < 0, col] = np.nan
        if invalid_count > 0:
            print(f"   - {col}: 负值无效数据置空 {invalid_count} 个。")
    return out


def apply_physical_rules_timestamp_level_with_counts(
    df: pd.DataFrame,
    cols: List[str],
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """在原始时间戳尺度剔除超物理范围值，并返回各指标剔除数量。"""
    out = df.copy()
    removed_count: Dict[str, int] = {col: 0 for col in cols}

    for col in cols:
        if col not in PHYSICAL_BOUNDS:
            continue
        lower, upper = PHYSICAL_BOUNDS[col]
        mask = out[col].notna() & ((out[col] < lower) | (out[col] > upper))
        removed_count[col] = int(mask.sum())
        out.loc[mask, col] = np.nan

    total_removed = sum(removed_count.values())
    print(f"📌 物理边界规则共标记异常值 {total_removed} 个。")
    for col, count in removed_count.items():
        if count > 0:
            print(f"   - {col}: 超出 {PHYSICAL_BOUNDS[col]} 的值置空 {count} 个。")
    return out, removed_count


def apply_physical_rules_timestamp_level(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """兼容原调用：仅返回清洗后的数据。"""
    out, _ = apply_physical_rules_timestamp_level_with_counts(df, cols)
    return out


def aggregate_to_daily_mean(df: pd.DataFrame, cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("【3/11】正在按自然日计算四类指标日均值...")
    temp = df[[TIME_COL] + cols].copy().set_index(TIME_COL).sort_index()

    daily_count = temp[cols].resample(DAILY_FREQ).count()
    daily_mean = temp[cols].resample(DAILY_FREQ).mean()

    full_index = pd.date_range(
        start=pd.to_datetime(START_DATE),
        end=pd.to_datetime(END_DATE) - pd.Timedelta(days=1),
        freq=DAILY_FREQ,
    )
    daily_mean = daily_mean.reindex(full_index)
    daily_count = daily_count.reindex(full_index).fillna(0).astype(int)
    daily_mean.index.name = TIME_COL
    daily_count.index.name = TIME_COL

    if MIN_OBS_PER_DAY > 1:
        low_count_mask = daily_count < MIN_OBS_PER_DAY
        daily_mean = daily_mean.mask(low_count_mask)
        print(f"📌 日均值质量控制：每天至少 {MIN_OBS_PER_DAY} 个有效观测点，否则置为空值。")

    return daily_mean, daily_count


# ==============================================================================
# 3. 日尺度异常清洗、时间切分、无未来泄露插补
# ==============================================================================
def apply_low_variability_sensor_rule_daily(
    df: pd.DataFrame,
    cols: List[str],
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """识别连续低变幅传感器停滞，并标记整个异常窗口。"""
    print("【4/11】正在执行日尺度连续低变幅传感器停滞检测...")
    out = df.copy()
    removed_counts: Dict[str, int] = {col: 0 for col in cols}

    for col in GROUP_A_SENSOR:
        if col not in cols or col not in out.columns:
            continue
        eps = float(DEAD_SENSOR_RANGE_EPS_MAP.get(col, 0.0))
        series = out[col]
        rolling_range = (
            series.rolling(DEAD_SENSOR_WINDOW_DAYS, min_periods=DEAD_SENSOR_WINDOW_DAYS).max()
            - series.rolling(DEAD_SENSOR_WINDOW_DAYS, min_periods=DEAD_SENSOR_WINDOW_DAYS).min()
        )
        full_window = series.notna().rolling(
            DEAD_SENSOR_WINDOW_DAYS, min_periods=DEAD_SENSOR_WINDOW_DAYS
        ).sum() == DEAD_SENSOR_WINDOW_DAYS
        rolling_unique = series.rolling(
            DEAD_SENSOR_WINDOW_DAYS, min_periods=DEAD_SENSOR_WINDOW_DAYS
        ).apply(lambda values: float(pd.Series(values).nunique(dropna=True)), raw=False)
        stalled_window = (
            full_window
            & (rolling_range <= eps)
            & (rolling_unique <= DEAD_SENSOR_MAX_UNIQUE_VALUES)
        )
        flagged_end_positions = np.flatnonzero(stalled_window.to_numpy())
        mask = pd.Series(False, index=out.index)
        for end_pos in flagged_end_positions:
            start_pos = max(0, int(end_pos) - DEAD_SENSOR_WINDOW_DAYS + 1)
            mask.iloc[start_pos:int(end_pos) + 1] = True
        newly_removed = mask & out[col].notna()
        removed_counts[col] = int(newly_removed.sum())
        out.loc[mask, col] = np.nan
        if removed_counts[col] > 0:
            print(
                f"   - {col}: {DEAD_SENSOR_WINDOW_DAYS} d范围≤{eps:g}且"
                f"窗口唯一值≤{DEAD_SENSOR_MAX_UNIQUE_VALUES}，新增置空 {removed_counts[col]} 天。"
            )
    return out, removed_counts


def apply_causal_dead_sensor_rule_daily(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """兼容旧函数名；实际执行连续低变幅停滞检测。"""
    out, _ = apply_low_variability_sensor_rule_daily(df, cols)
    return out


def validate_fixed_date_configuration() -> None:
    """检查固定日期边界；允许验证集结束后直接进入测试集。"""
    start = pd.to_datetime(START_DATE)
    train_end = pd.to_datetime(TRAIN_END_DATE)
    val_end = pd.to_datetime(VAL_END_DATE)
    test_start = pd.to_datetime(TEST_START_DATE)
    end = pd.to_datetime(END_DATE)
    if not (start < train_end < val_end <= test_start < end):
        raise ValueError(
            "固定日期必须满足 START_DATE < TRAIN_END_DATE < VAL_END_DATE "
            "<= TEST_START_DATE < END_DATE。"
        )


def get_split_label(index: pd.DatetimeIndex) -> pd.Series:
    """为日尺度日期生成 train、val、transition、test 四阶段标签。"""
    validate_fixed_date_configuration()
    labels = pd.Series("outside", index=index, dtype="string")
    train_end = pd.to_datetime(TRAIN_END_DATE)
    val_end = pd.to_datetime(VAL_END_DATE)
    test_start = pd.to_datetime(TEST_START_DATE)
    labels.loc[(index >= pd.to_datetime(START_DATE)) & (index < train_end)] = "train"
    labels.loc[(index >= train_end) & (index < val_end)] = "val"
    labels.loc[(index >= val_end) & (index < test_start)] = "transition"
    labels.loc[(index >= test_start) & (index < pd.to_datetime(END_DATE))] = "test"
    return labels


def split_by_time(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按预先确定的固定日期切分为训练、验证、过渡恢复和测试四阶段。"""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("split_by_time要求DataFrame使用DatetimeIndex。")
    validate_fixed_date_configuration()

    start = pd.to_datetime(START_DATE)
    train_end = pd.to_datetime(TRAIN_END_DATE)
    val_end = pd.to_datetime(VAL_END_DATE)
    test_start = pd.to_datetime(TEST_START_DATE)
    end = pd.to_datetime(END_DATE)

    selected = df.loc[(df.index >= start) & (df.index < end)].copy()
    train = selected.loc[(selected.index >= start) & (selected.index < train_end)].copy()
    val = selected.loc[(selected.index >= train_end) & (selected.index < val_end)].copy()
    transition = selected.loc[
        (selected.index >= val_end) & (selected.index < test_start)
    ].copy()
    test = selected.loc[(selected.index >= test_start) & (selected.index < end)].copy()

    # 训练集、验证集和测试集必须非空；过渡恢复期允许为空。
    empty_names = [
        name for name, frame in [
            ("训练集", train), ("验证集", val), ("测试集", test),
        ] if frame.empty
    ]
    if empty_names:
        raise ValueError(
            f"以下固定时间阶段为空：{empty_names}。请检查站点有效日期或配置边界。"
        )
    return train, val, transition, test


def make_split_range_table(
    station_name: str,
    train: pd.DataFrame,
    val: pd.DataFrame,
    transition: pd.DataFrame,
    test: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    items = [
        ("训练集", train, "是", "拟合模型、缩放器、异常阈值和插补先验"),
        ("验证集", val, "是", "早停与超参数选择；不拟合任何预处理参数"),
        ("过渡恢复期", transition, "否", "仅维持因果历史状态和测试前时序连续性"),
        ("测试集", test, "是", "最终独立评价；目标日必须为真实观测"),
    ]
    for label, frame, participates, purpose in items:
        if frame.empty:
            start_text = ""
            end_text = ""
            if label == "过渡恢复期":
                purpose = "本次7:2:1切分未设置单独过渡恢复期"
        else:
            start_text = frame.index.min().strftime("%Y-%m-%d")
            end_text = frame.index.max().strftime("%Y-%m-%d")
        rows.append({
            "站点": station_name,
            "数据集": label,
            "起始日期": start_text,
            "结束日期": end_text,
            "日尺度天数": int(len(frame)),
            "是否参与模型拟合或评价": participates,
            "用途": purpose,
        })
    return pd.DataFrame(rows)


def fit_outlier_thresholds(train_df: pd.DataFrame, cols: List[str]) -> Dict[str, Tuple[float, float]]:
    """仅在训练集上拟合异常阈值，避免信息泄露。"""
    print("【5/11】正在仅用训练集拟合异常阈值...")
    thresholds: Dict[str, Tuple[float, float]] = {}

    for col in cols:
        physical_low, physical_high = PHYSICAL_BOUNDS.get(col, (-np.inf, np.inf))
        s = train_df[col].dropna()

        if s.empty:
            print(f"⚠️ 指标 {col} 在训练集中全为空，异常阈值使用物理边界。")
            thresholds[col] = (physical_low, physical_high)
            continue

        if col in GROUP_A_SENSOR:
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = max(float(q3 - q1), 0.1)
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        else:
            s_log = np.log1p(s.clip(lower=0))
            q1_log, q3_log = s_log.quantile(0.25), s_log.quantile(0.75)
            iqr_log = max(float(q3_log - q1_log), 0.8)
            # 四指标论文中，总磷和藻密度的极端波动是研究对象之一，放宽 log-IQR 倍数。
            mult = 6.0 if col in ["总磷", "藻密度"] else 3.5
            low = np.expm1(q1_log - mult * iqr_log)
            high = np.expm1(q3_log + mult * iqr_log)

        thresholds[col] = (float(max(low, physical_low)), float(min(high, physical_high)))
        print(f"   - {col}: 异常阈值 [{thresholds[col][0]:.6g}, {thresholds[col][1]:.6g}]")

    return thresholds


def apply_outlier_thresholds_with_counts(
    df: pd.DataFrame,
    thresholds: Dict[str, Tuple[float, float]],
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    out = df.copy()
    removed_counts: Dict[str, int] = {}
    for col, (low, high) in thresholds.items():
        if col not in out.columns:
            continue
        mask = out[col].notna() & ((out[col] < low) | (out[col] > high))
        removed_counts[col] = int(mask.sum())
        out.loc[mask, col] = np.nan
        if removed_counts[col] > 0:
            print(f"   - {col}: 训练集阈值规则新增置空 {removed_counts[col]} 天。")
    return out, removed_counts


def apply_outlier_thresholds(df: pd.DataFrame, thresholds: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
    """兼容原调用：仅返回阈值清洗后的数据。"""
    out, _ = apply_outlier_thresholds_with_counts(df, thresholds)
    return out


def make_high_value_preservation_report(
    station_name: str,
    train_reference: pd.DataFrame,
    before_threshold_clean: pd.DataFrame,
    after_threshold_clean: pd.DataFrame,
    cols: List[str],
) -> pd.DataFrame:
    """使用本站点训练集Q90评估总磷和藻密度高值在异常清洗后的保留情况。"""
    rows = []
    for col in ["总磷", "藻密度"]:
        if col not in cols or col not in train_reference.columns:
            continue
        train_values = train_reference[col].dropna()
        if train_values.empty:
            threshold = np.nan
            before_count = after_count = removed_count = 0
            retention = np.nan
        else:
            threshold = float(train_values.quantile(HIGH_VALUE_REFERENCE_QUANTILE))
            before_mask = before_threshold_clean[col].notna() & (
                before_threshold_clean[col] > threshold
            )
            after_retained = before_mask & after_threshold_clean[col].notna()
            before_count = int(before_mask.sum())
            after_count = int(after_retained.sum())
            removed_count = before_count - after_count
            retention = after_count / before_count if before_count else np.nan
        rows.append({
            "站点": station_name,
            "指标": col,
            "高值阈值来源": f"训练集Q{int(HIGH_VALUE_REFERENCE_QUANTILE * 100)}",
            "高值阈值": threshold,
            "清洗前高值天数": before_count,
            "清洗后保留高值天数": after_count,
            "被异常阈值删除的高值天数": removed_count,
            "高值保留率": retention,
        })
    return pd.DataFrame(rows)


def make_cleaning_removal_report(
    station_name: str,
    cols: List[str],
    physical_counts: Dict[str, int],
    dead_sensor_counts: Dict[str, int],
    train_outlier_counts: Dict[str, int],
    val_outlier_counts: Dict[str, int],
    transition_outlier_counts: Dict[str, int],
    test_outlier_counts: Dict[str, int],
) -> pd.DataFrame:
    rows = []
    for col in cols:
        rows.append({
            "站点": station_name,
            "指标": col,
            "物理边界剔除_原始时间戳数": int(physical_counts.get(col, 0)),
            "低变幅停滞剔除_日数": int(dead_sensor_counts.get(col, 0)),
            "训练集异常阈值剔除_日数": int(train_outlier_counts.get(col, 0)),
            "验证集异常阈值剔除_日数": int(val_outlier_counts.get(col, 0)),
            "过渡恢复期异常阈值剔除_日数": int(transition_outlier_counts.get(col, 0)),
            "测试集异常阈值剔除_日数": int(test_outlier_counts.get(col, 0)),
            "异常阈值剔除总日数": int(
                train_outlier_counts.get(col, 0)
                + val_outlier_counts.get(col, 0)
                + transition_outlier_counts.get(col, 0)
                + test_outlier_counts.get(col, 0)
            ),
        })
    return pd.DataFrame(rows)


@dataclass
class BaselineModel:
    log_space: bool
    month_median: pd.Series
    global_median: float


def fit_baseline_models(train_df: pd.DataFrame, cols: List[str]) -> Dict[str, BaselineModel]:
    print("【6/11】正在仅用训练集拟合季节基线...")
    models: Dict[str, BaselineModel] = {}
    month = pd.Series(train_df.index.month, index=train_df.index, name="month")

    for col in cols:
        log_space = col in GROUP_B_SKEWED_CLEANING
        raw = train_df[col].copy()
        transformed = np.log1p(raw.clip(lower=0)) if log_space else raw
        temp = pd.DataFrame({"value": transformed, "month": month}).dropna(subset=["value"])
        physical_low, physical_high = PHYSICAL_BOUNDS.get(col, (0.0, 1.0))

        fallback_raw = physical_low if log_space else (physical_low + physical_high) / 2.0
        fallback_transformed = np.log1p(fallback_raw) if log_space else fallback_raw

        if temp.empty:
            print(f"⚠️ 指标 {col} 训练集全为空，季节基线使用 fallback。")
            month_median = pd.Series(dtype=float)
            global_median = fallback_transformed
        else:
            month_median = temp.groupby("month")["value"].median()
            global_median = temp["value"].median()
            if pd.isna(global_median):
                global_median = fallback_transformed

        models[col] = BaselineModel(
            log_space=log_space,
            month_median=month_median,
            global_median=float(global_median),
        )
    return models


def make_baseline_frame(index: pd.DatetimeIndex, models: Dict[str, BaselineModel]) -> pd.DataFrame:
    baseline = pd.DataFrame(index=index)
    for col, model in models.items():
        values = []
        for ts in index:
            value = model.month_median.get(ts.month, np.nan)
            if pd.isna(value):
                value = model.global_median
            if model.log_space:
                value = np.expm1(value)
            values.append(value)
        baseline[col] = values
    return baseline


def fit_diff_caps(train_df: pd.DataFrame, cols: List[str]) -> Dict[str, float]:
    """仅用训练集拟合单步变化幅度上限，只统计连续有效日。"""
    print("【6.5/11】正在仅用训练集拟合单步变化幅度上限...")
    caps: Dict[str, float] = {}
    for col in cols:
        s = train_df[col].copy()
        if col in GROUP_B_SKEWED_CLEANING:
            s = np.log1p(s.clip(lower=0))
        valid = s.notna()
        consecutive_valid = valid & valid.shift(1, fill_value=False).astype(bool)
        diffs = s.diff().abs()
        diffs = diffs[consecutive_valid].dropna()
        if diffs.empty:
            cap = 1e-8
            print(f"⚠️ 指标 {col} 无连续有效日，变化上限使用默认值 {cap}。")
        else:
            cap = diffs.quantile(0.99)
            if pd.isna(cap) or cap <= 0:
                cap = max(float(diffs.median()) if not diffs.empty else 0.0, 1e-8)
        caps[col] = float(max(cap, 1e-8))
    return caps


def _to_working_space(value: float, col: str) -> float:
    if col in GROUP_B_SKEWED_CLEANING:
        return float(np.log1p(max(value, 0.0)))
    return float(value)


def _from_working_space(value: float, col: str) -> float:
    if col in GROUP_B_SKEWED_CLEANING:
        return float(np.expm1(value))
    return float(value)


def _clip_to_physical_bounds(value: float, col: str) -> float:
    low, high = PHYSICAL_BOUNDS.get(col, (-np.inf, np.inf))
    return float(np.clip(value, low, high))


def initialize_causal_state(cols: List[str]) -> Dict[str, Dict[str, object]]:
    return {col: {"history": [], "gap_run_len": 0} for col in cols}


def causal_hierarchical_impute(
    df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    diff_caps: Dict[str, float],
    cols: List[str],
    state: Optional[Dict[str, Dict[str, object]]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, object]]]:
    """因果分层插补：只使用历史状态和训练集统计先验，不使用未来观测值。"""
    out = df.copy()
    if state is None:
        state = initialize_causal_state(cols)

    for ts in out.index:
        for col in cols:
            raw_value = out.at[ts, col]
            baseline_raw = baseline_df.at[ts, col]
            baseline_t = _to_working_space(float(baseline_raw), col)
            col_state = state[col]
            history: List[float] = col_state["history"]  # type: ignore[assignment]

            if pd.notna(raw_value):
                clipped_raw = _clip_to_physical_bounds(float(raw_value), col)
                out.at[ts, col] = clipped_raw
                history.append(_to_working_space(clipped_raw, col))
                col_state["gap_run_len"] = 0
                continue

            col_state["gap_run_len"] = int(col_state["gap_run_len"]) + 1
            run_len = int(col_state["gap_run_len"])

            if len(history) == 0:
                fill_t = baseline_t
            else:
                last_t = history[-1]
                if len(history) >= 2:
                    slope = history[-1] - history[-2]
                    slope = float(np.clip(slope, -diff_caps[col], diff_caps[col]))
                else:
                    slope = 0.0

                if run_len <= SHORT_GAP_POINTS:
                    local_pred = last_t + slope
                    base_weight = SHORT_BASE_WEIGHT_SKEWED if col in GROUP_B_SKEWED_CLEANING else SHORT_BASE_WEIGHT_NORMAL
                elif run_len <= LONG_GAP_POINTS:
                    progress = (run_len - SHORT_GAP_POINTS) / max(LONG_GAP_POINTS - SHORT_GAP_POINTS, 1)
                    progress = float(np.clip(progress, 0.0, 1.0))
                    local_pred = last_t + slope * (1.0 - progress)
                    base_weight = MEDIUM_BASE_WEIGHT_START + (MEDIUM_BASE_WEIGHT_END - MEDIUM_BASE_WEIGHT_START) * progress
                else:
                    local_pred = baseline_t
                    base_weight = 1.0

                fill_t = (1.0 - base_weight) * local_pred + base_weight * baseline_t

            fill_raw = _clip_to_physical_bounds(_from_working_space(fill_t, col), col)
            out.at[ts, col] = fill_raw
            history.append(_to_working_space(fill_raw, col))

    return out, state


# ==============================================================================
# 4. 建模宽表、观测掩码、质量报告
# ==============================================================================
def build_daily_model_features(df_clean: pd.DataFrame, cols: List[str], reset_first_diff: bool = True) -> pd.DataFrame:
    base = df_clean[cols].copy()
    month = pd.Series(df_clean.index.month, index=df_clean.index, name="month")
    dayofyear = pd.Series(df_clean.index.dayofyear, index=df_clean.index, name="dayofyear")
    dayofyear_sin = np.sin(2 * np.pi * dayofyear / 365.25)
    dayofyear_cos = np.cos(2 * np.pi * dayofyear / 365.25)
    dayofyear_sin.name = "dayofyear_sin"
    dayofyear_cos.name = "dayofyear_cos"

    diff = base.diff().add_suffix("_diff")
    if reset_first_diff and len(diff) > 0:
        diff.iloc[0] = 0.0

    wide = pd.concat([base, month, dayofyear_sin, dayofyear_cos, diff], axis=1)
    if wide.isna().any().any():
        missing_cols = wide.columns[wide.isna().any()].tolist()
        raise ValueError(f"建模宽表中仍存在缺失值，请检查以下列：{missing_cols}")
    return wide


def make_observed_gap_mask_table(after_clean_before_impute: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    quality = pd.DataFrame(index=after_clean_before_impute.index)
    for col in cols:
        observed = after_clean_before_impute[col].notna()
        gap_len = compute_gap_len_from_observed(observed)
        quality[f"{col}_observed_mask"] = observed.astype(int)
        quality[f"{col}_gap_len"] = gap_len.astype(float)
    quality.index.name = TIME_COL
    return quality


def attach_quality_columns(wide: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    q = quality.reindex(wide.index)
    if q.isna().any().any():
        raise ValueError("观测掩码与建模宽表索引未完全对齐，请检查时间索引。")
    return pd.concat([wide, q], axis=1)


def _max_consecutive_missing(values: np.ndarray) -> float:
    """返回0/1缺失标记数组中的最长连续1长度。"""
    max_run = 0
    current_run = 0
    for value in values:
        if bool(value):
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 0
    return float(max_run)


def make_model_window_quality_table(
    after_clean_before_impute: pd.DataFrame,
    cols: List[str],
    lookback_days: int = MODEL_LOOKBACK_DAYS,
    min_completeness: float = MIN_INPUT_WINDOW_COMPLETENESS,
    max_gap_days: int = MAX_INPUT_WINDOW_GAP_DAYS,
) -> pd.DataFrame:
    """生成14 d输入窗口质量和各目标样本可用性标记。

    输入窗口严格使用目标日前的历史日期，不包含目标日。当前主切分无单独过渡期。
    """
    if lookback_days <= 0:
        raise ValueError("lookback_days必须为正整数。")
    use_cols = [col for col in cols if col in after_clean_before_impute.columns]
    if not use_cols:
        raise ValueError("没有可用于计算输入窗口质量的指标列。")

    observed = after_clean_before_impute[use_cols].notna()
    historical_observed = observed.astype(float).shift(1)
    per_feature_completeness = historical_observed.rolling(
        lookback_days, min_periods=lookback_days
    ).mean()

    missing = (~observed).astype(float).shift(1)
    per_feature_max_gap = pd.DataFrame(index=after_clean_before_impute.index)
    for col in use_cols:
        per_feature_max_gap[col] = missing[col].rolling(
            lookback_days, min_periods=lookback_days
        ).apply(_max_consecutive_missing, raw=True)

    quality = pd.DataFrame(index=after_clean_before_impute.index)
    quality["dataset_split"] = get_split_label(after_clean_before_impute.index)
    quality[f"all_features_input_completeness_{lookback_days}d"] = (
        per_feature_completeness.mean(axis=1)
    )
    quality[f"worst_feature_input_completeness_{lookback_days}d"] = (
        per_feature_completeness.min(axis=1)
    )
    quality[f"max_feature_gap_{lookback_days}d"] = per_feature_max_gap.max(axis=1)

    allowed_split = quality["dataset_split"].isin(["train", "val", "test"])
    common_window_ok = (
        quality[f"all_features_input_completeness_{lookback_days}d"] >= min_completeness
    ) & (quality[f"max_feature_gap_{lookback_days}d"] <= max_gap_days)

    for col in use_cols:
        quality[f"{col}_target_observed"] = observed[col].astype(int)
        quality[f"{col}_input_completeness_{lookback_days}d"] = per_feature_completeness[col]
        quality[f"{col}_input_max_gap_{lookback_days}d"] = per_feature_max_gap[col]
        eligible = observed[col] & common_window_ok & allowed_split
        quality[f"{col}_eligible_{lookback_days}d"] = eligible.fillna(False).astype(int)

    quality.index.name = TIME_COL
    return quality


def summarize_model_window_quality(
    station_name: str,
    quality: pd.DataFrame,
    cols: List[str],
    lookback_days: int = MODEL_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """按站点、阶段和目标指标汇总真实目标日与合格样本数量。"""
    rows: List[Dict[str, Any]] = []
    label_map = {
        "train": "训练集", "val": "验证集",
        "transition": "过渡恢复期", "test": "测试集",
    }
    for split_key, split_label in label_map.items():
        split_frame = quality.loc[quality["dataset_split"] == split_key]
        for col in cols:
            target_col = f"{col}_target_observed"
            eligible_col = f"{col}_eligible_{lookback_days}d"
            if target_col not in split_frame.columns:
                continue
            target_count = int(split_frame[target_col].sum())
            eligible_count = int(split_frame[eligible_col].sum())
            rows.append({
                "站点": station_name,
                "数据集": split_label,
                "指标": col,
                "日历天数": int(len(split_frame)),
                "真实目标日数": target_count,
                f"合格{lookback_days}日窗口样本数": eligible_count,
                "合格样本占真实目标日比例": (
                    eligible_count / target_count if target_count else np.nan
                ),
                "输入窗口完整率阈值": MIN_INPUT_WINDOW_COMPLETENESS,
                "输入窗口最大连续缺失阈值_天": MAX_INPUT_WINDOW_GAP_DAYS,
            })
    return pd.DataFrame(rows)


def make_quality_report(
    daily_before_impute: pd.DataFrame,
    basic_clean_before_impute: pd.DataFrame,
    model_clean_before_impute: pd.DataFrame,
    train_clean: pd.DataFrame,
    val_clean: pd.DataFrame,
    transition_clean: pd.DataFrame,
    test_clean: pd.DataFrame,
    df_filled_all: pd.DataFrame,
    daily_count: pd.DataFrame,
    cols: List[str],
) -> pd.DataFrame:
    report_rows = []
    split_frames = {
        "train": train_clean,
        "val": val_clean,
        "transition": transition_clean,
        "test": test_clean,
    }
    for col in cols:
        row = {
            "指标": col,
            "日均值阶段缺失率": float(daily_before_impute[col].isna().mean()),
            "基础清洗后插补前缺失率": float(basic_clean_before_impute[col].isna().mean()),
            "建模异常清洗后插补前缺失率": float(model_clean_before_impute[col].isna().mean()),
            "最终插补后缺失率": float(df_filled_all[col].isna().mean()),
            "日均值阶段有效天数": int(daily_before_impute[col].notna().sum()),
            "基础清洗后插补前有效天数": int(basic_clean_before_impute[col].notna().sum()),
            "建模异常清洗后插补前有效天数": int(model_clean_before_impute[col].notna().sum()),
            "最终有效天数": int(df_filled_all[col].notna().sum()),
            "日均值平均有效观测点数": float(daily_count[col].mean()) if col in daily_count.columns else np.nan,
        }
        for split_name, split_df in split_frames.items():
            row[f"{split_name}_异常清洗后缺失率"] = float(split_df[col].isna().mean())
            row[f"{split_name}_异常清洗后有效天数"] = int(split_df[col].notna().sum())
        report_rows.append(row)
    return pd.DataFrame(report_rows)


def export_thresholds_and_caps(
    outlier_thresholds: Dict[str, Tuple[float, float]],
    diff_caps: Dict[str, float],
    output_dir: str,
) -> None:
    rows = []
    for col, (low, high) in outlier_thresholds.items():
        rows.append({
            "指标": col,
            "异常下限": low,
            "异常上限": high,
            "日尺度单步变化上限": diff_caps.get(col, np.nan),
        })
    pd.DataFrame(rows).to_csv(
        os.path.join(output_dir, "daily_cleaning_thresholds_and_caps.csv"),
        index=False,
        encoding="utf-8-sig",
    )


# ==============================================================================
# 5. 论文统计表与图表
# ==============================================================================
def shapiro_p_value(series: pd.Series, max_sample: int = 5000) -> float:
    s = series.dropna()
    if len(s) < 3:
        return np.nan
    if len(s) > max_sample:
        s = s.sample(n=max_sample, random_state=42)
    try:
        _, p_value = shapiro(s)
        return float(p_value)
    except Exception:
        return np.nan


def format_p_value(p: float):
    if pd.isna(p):
        return np.nan
    if p < 0.001:
        return "<0.001"
    return round(float(p), 3)


def make_statistical_summary(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """生成EI主文统计字段；完整表仍保留最小值和最大值供补充材料使用。"""
    rows = []
    for col in cols:
        s = df[col].dropna()
        base_row = {
            "指标": col,
            "有效样本数": int(s.size),
            "缺失率": float(df[col].isna().mean()),
            "数据类型": DATA_TYPE_MAP.get(col, ""),
        }
        if s.empty:
            rows.append({
                **base_row,
                "均值": np.nan, "中位数": np.nan, "标准差": np.nan,
                "最小值": np.nan, "最大值": np.nan, "IQR": np.nan,
                "偏度": np.nan, "峰度": np.nan,
                "Shapiro-Wilk(P)": np.nan, "CV": np.nan,
            })
            continue
        mean_value = s.mean()
        std_value = s.std(ddof=1)
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        cv_value = std_value / mean_value if mean_value != 0 else np.nan
        rows.append({
            **base_row,
            "均值": mean_value,
            "中位数": s.median(),
            "标准差": std_value,
            "最小值": s.min(),
            "最大值": s.max(),
            "IQR": q3 - q1,
            "偏度": s.skew(),
            "峰度": s.kurt(),
            "Shapiro-Wilk(P)": format_p_value(shapiro_p_value(s)),
            "CV": cv_value,
        })
    out = pd.DataFrame(rows)
    ordered = [
        "指标", "有效样本数", "缺失率", "均值", "中位数", "标准差",
        "最小值", "最大值", "IQR", "偏度", "峰度",
        "Shapiro-Wilk(P)", "CV", "数据类型",
    ]
    out = out.reindex(columns=ordered)
    numeric_cols = [
        "缺失率", "均值", "中位数", "标准差", "最小值", "最大值",
        "IQR", "偏度", "峰度", "CV",
    ]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").round(4)
    return out


def make_main_statistical_summary(full_summary: pd.DataFrame) -> pd.DataFrame:
    """EI正文建议表：不展示最小值和最大值。"""
    cols = [
        "站点", "指标", "有效样本数", "缺失率", "均值", "中位数",
        "标准差", "IQR", "偏度", "峰度", "Shapiro-Wilk(P)", "CV", "数据类型",
    ]
    return full_summary[[col for col in cols if col in full_summary.columns]].copy()


def make_candidate_preprocess_factor_table(cols: List[str]) -> pd.DataFrame:
    """生成表3候选预处理因素；不包含测试集确定的最终方案。"""
    rows = []
    for col in cols:
        item = CANDIDATE_PREPROCESS_FACTOR_MAP.get(col, {})
        rows.append({
            "指标类型": item.get("指标类型", DATA_TYPE_MAP.get(col, "")),
            "代表指标": col,
            "候选处理因素": item.get("候选处理因素", ""),
            "基准方案": item.get("基准方案", "MinMaxScaler"),
            "说明": "候选处理因素，不是基于测试集结果确定的最终方案",
        })
    return pd.DataFrame(rows)










# ==============================================================================
# 6. 五站点主流程与汇总
# ==============================================================================
def build_station_summary_row(
    station_name: str,
    raw_record_count: int,
    in_range_record_count: int,
    basic_clean: Optional[pd.DataFrame],
    model_clean: Optional[pd.DataFrame],
    filled: Optional[pd.DataFrame],
    cols: List[str],
    status: str,
    message: str,
    split_range_table: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """构建根目录中的站点处理汇总记录。"""
    row: Dict[str, Any] = {
        "站点": station_name,
        "原始记录数": int(raw_record_count),
        "指定时段记录数": int(in_range_record_count),
        "有效起始日期": "",
        "有效结束日期": "",
        "日尺度天数": 0,
        "训练集时间": "",
        "验证集时间": "",
        "过渡恢复期时间": "未设置",
        "测试集时间": "",
        "处理状态": status,
        "说明": message,
    }

    if basic_clean is not None and not basic_clean.empty:
        row["有效起始日期"] = basic_clean.index.min().strftime("%Y-%m-%d")
        row["有效结束日期"] = basic_clean.index.max().strftime("%Y-%m-%d")
        row["日尺度天数"] = int(len(basic_clean))

    if split_range_table is not None and not split_range_table.empty:
        label_to_col = {
            "训练集": "训练集时间",
            "验证集": "验证集时间",
            "过渡恢复期": "过渡恢复期时间",
            "测试集": "测试集时间",
        }
        for _, split_row in split_range_table.iterrows():
            label = split_row.get("数据集")
            if label in label_to_col:
                row[label_to_col[label]] = f"{split_row['起始日期']}—{split_row['结束日期']}"

    for col in ALL_TARGETS:
        if basic_clean is not None and col in basic_clean.columns and len(basic_clean) > 0:
            row[f"{col}_基础清洗后有效天数"] = int(basic_clean[col].notna().sum())
            row[f"{col}_基础清洗后缺失率"] = float(basic_clean[col].isna().mean())
        else:
            row[f"{col}_基础清洗后有效天数"] = 0
            row[f"{col}_基础清洗后缺失率"] = np.nan

        if model_clean is not None and col in model_clean.columns and len(model_clean) > 0:
            row[f"{col}_建模清洗后有效天数"] = int(model_clean[col].notna().sum())
            row[f"{col}_建模清洗后缺失率"] = float(model_clean[col].isna().mean())
        else:
            row[f"{col}_建模清洗后有效天数"] = 0
            row[f"{col}_建模清洗后缺失率"] = np.nan

        if filled is not None and col in filled.columns and len(filled) > 0:
            row[f"{col}_最终有效天数"] = int(filled[col].notna().sum())
            row[f"{col}_最终缺失率"] = float(filled[col].isna().mean())
        else:
            row[f"{col}_最终有效天数"] = 0
            row[f"{col}_最终缺失率"] = np.nan

    return row


def preprocess_one_station(
    df_raw: pd.DataFrame,
    existing_cols: List[str],
    station_name: str,
    output_dir: str,
) -> Dict[str, Any]:
    """对一个站点独立执行原有日尺度清洗、插补和建模数据导出流程。"""
    ensure_dir(output_dir)

    station_df = select_station_frame(df_raw, station_name)
    raw_record_count = int(len(station_df))
    if station_df.empty:
        raise ValueError(f"原始数据中不存在站点：{station_name}")

    print("\n" + "=" * 78)
    print(f"🚀 开始处理站点：{station_name}")
    print("=" * 78)

    print(f"【{station_name} 1/11】正在处理维护状态、时间范围、负值和物理边界...")
    df_basic = apply_maintenance_rule(station_df, existing_cols)
    df_basic = filter_time_range(df_basic)
    in_range_record_count = int(len(df_basic))
    df_basic = apply_negative_invalid_rule(df_basic, existing_cols)
    df_basic, physical_removed_counts = apply_physical_rules_timestamp_level_with_counts(
        df_basic, existing_cols
    )

    daily_mean_raw, daily_count = aggregate_to_daily_mean(df_basic, existing_cols)
    daily_mean_raw, daily_count = trim_all_empty_edges(daily_mean_raw, daily_count, existing_cols)

    # 基础清洗后、插补前数据：用于论文统计表、时间序列图和概率分布图。
    daily_after_basic_clean, dead_sensor_removed_counts = apply_low_variability_sensor_rule_daily(
        daily_mean_raw, existing_cols
    )
    daily_after_basic_clean, daily_count = trim_all_empty_edges(
        daily_after_basic_clean, daily_count, existing_cols
    )
    daily_mean_raw = daily_mean_raw.reindex(daily_after_basic_clean.index)
    daily_after_basic_clean.index.name = TIME_COL

    export_csv(daily_mean_raw, os.path.join(output_dir, "daily_mean_before_imputation.csv"))
    export_excel(daily_mean_raw, os.path.join(output_dir, "daily_mean_before_imputation.xlsx"))
    export_csv(daily_count, os.path.join(output_dir, "daily_valid_observation_count.csv"))
    export_csv(
        daily_after_basic_clean,
        os.path.join(output_dir, "daily_mean_after_basic_clean_before_imputation.csv"),
    )
    export_excel(
        daily_after_basic_clean,
        os.path.join(output_dir, "daily_mean_after_basic_clean_before_imputation.xlsx"),
    )

    detection_report_all = pd.DataFrame(
        df_raw.attrs.get("detection_limit_report_records", [])
    )
    if not detection_report_all.empty:
        station_detection_report = detection_report_all.loc[
            detection_report_all["站点"] == station_name
        ].copy()
        station_detection_report.to_csv(
            os.path.join(output_dir, "低于检出限处理报告.csv"),
            index=False,
            encoding="utf-8-sig",
        )
        station_detection_report.to_excel(
            os.path.join(output_dir, "低于检出限处理报告.xlsx"), index=False
        )

    print(f"【{station_name} 2/11】正在生成论文统计表和图表...")
    full_stat_summary = make_statistical_summary(daily_after_basic_clean, existing_cols)
    full_stat_summary.insert(0, "站点", station_name)
    main_stat_summary = make_main_statistical_summary(full_stat_summary)
    save_plain_table(
        main_stat_summary,
        os.path.join(output_dir, "表2_代表性指标统计特征.csv"),
        os.path.join(output_dir, "表2_代表性指标统计特征.xlsx"),
    )
    save_plain_table(
        full_stat_summary,
        os.path.join(output_dir, "表S5_五站点四指标完整统计特征.csv"),
        os.path.join(output_dir, "表S5_五站点四指标完整统计特征.xlsx"),
    )

    candidate_factor_table = make_candidate_preprocess_factor_table(existing_cols)
    save_plain_table(
        candidate_factor_table,
        os.path.join(output_dir, "表3_候选预处理因素设计.csv"),
        os.path.join(output_dir, "表3_候选预处理因素设计.xlsx"),
    )


    print(
        f"【{station_name} 3/11】正在按固定日期切分训练集、验证集和测试集（无单独过渡期）..."
    )
    train_rule, val_rule, transition_rule, test_rule = split_by_time(
        daily_after_basic_clean
    )
    split_range_table = make_split_range_table(
        station_name, train_rule, val_rule, transition_rule, test_rule
    )
    split_range_table.to_csv(
        os.path.join(output_dir, "训练验证测试时间范围.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    split_range_table.to_excel(
        os.path.join(output_dir, "训练验证测试时间范围.xlsx"), index=False
    )

    outlier_thresholds = fit_outlier_thresholds(train_rule, existing_cols)
    train_clean, train_outlier_counts = apply_outlier_thresholds_with_counts(
        train_rule, outlier_thresholds
    )
    val_clean, val_outlier_counts = apply_outlier_thresholds_with_counts(
        val_rule, outlier_thresholds
    )
    transition_clean, transition_outlier_counts = apply_outlier_thresholds_with_counts(
        transition_rule, outlier_thresholds
    )
    test_clean, test_outlier_counts = apply_outlier_thresholds_with_counts(
        test_rule, outlier_thresholds
    )

    after_clean_before_impute = pd.concat(
        [train_clean, val_clean, transition_clean, test_clean], axis=0
    )
    after_clean_before_impute.index.name = TIME_COL
    export_csv(
        after_clean_before_impute,
        os.path.join(output_dir, "daily_mean_after_clean_before_imputation.csv"),
    )
    export_excel(
        after_clean_before_impute,
        os.path.join(output_dir, "daily_mean_after_clean_before_imputation.xlsx"),
    )

    cleaning_removal_report = make_cleaning_removal_report(
        station_name=station_name,
        cols=existing_cols,
        physical_counts=physical_removed_counts,
        dead_sensor_counts=dead_sensor_removed_counts,
        train_outlier_counts=train_outlier_counts,
        val_outlier_counts=val_outlier_counts,
        transition_outlier_counts=transition_outlier_counts,
        test_outlier_counts=test_outlier_counts,
    )
    cleaning_removal_report.to_csv(
        os.path.join(output_dir, "清洗剔除数量报告.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    cleaning_removal_report.to_excel(
        os.path.join(output_dir, "清洗剔除数量报告.xlsx"), index=False
    )

    high_value_report = make_high_value_preservation_report(
        station_name=station_name,
        train_reference=train_rule,
        before_threshold_clean=daily_after_basic_clean,
        after_threshold_clean=after_clean_before_impute,
        cols=existing_cols,
    )
    high_value_report.to_csv(
        os.path.join(output_dir, "总磷藻密度高值保留报告.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    high_value_report.to_excel(
        os.path.join(output_dir, "总磷藻密度高值保留报告.xlsx"), index=False
    )

    observed_gap_mask = make_observed_gap_mask_table(after_clean_before_impute, existing_cols)
    export_csv(observed_gap_mask, os.path.join(output_dir, "daily_observed_gap_mask.csv"))

    model_window_quality = make_model_window_quality_table(
        after_clean_before_impute, existing_cols
    )
    export_csv(
        model_window_quality,
        os.path.join(output_dir, "model_window_quality_14d.csv"),
    )
    export_excel(
        model_window_quality,
        os.path.join(output_dir, "model_window_quality_14d.xlsx"),
    )
    model_window_summary = summarize_model_window_quality(
        station_name, model_window_quality, existing_cols
    )
    model_window_summary.to_csv(
        os.path.join(output_dir, "14日输入窗口质量汇总.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    model_window_summary.to_excel(
        os.path.join(output_dir, "14日输入窗口质量汇总.xlsx"), index=False
    )

    baseline_models = fit_baseline_models(train_clean, existing_cols)
    diff_caps = fit_diff_caps(train_clean, existing_cols)
    train_baseline = make_baseline_frame(train_clean.index, baseline_models)
    val_baseline = make_baseline_frame(val_clean.index, baseline_models)
    transition_baseline = make_baseline_frame(transition_clean.index, baseline_models)
    test_baseline = make_baseline_frame(test_clean.index, baseline_models)

    print(f"【{station_name} 4/11】正在执行无未来泄露的分层插补...")
    state = initialize_causal_state(existing_cols)
    train_filled, state = causal_hierarchical_impute(
        train_clean, train_baseline, diff_caps, existing_cols, state
    )
    val_filled, state = causal_hierarchical_impute(
        val_clean, val_baseline, diff_caps, existing_cols, state
    )
    transition_filled, state = causal_hierarchical_impute(
        transition_clean, transition_baseline, diff_caps, existing_cols, state
    )
    test_filled, state = causal_hierarchical_impute(
        test_clean, test_baseline, diff_caps, existing_cols, state
    )
    df_filled_all = pd.concat(
        [train_filled, val_filled, transition_filled, test_filled], axis=0
    )

    print(f"【{station_name} 5/11】正在构建日尺度建模宽表并导出...")
    # 先在完整因果时间轴上计算差分，再按日期切片，保证验证集和测试集首日
    # 的差分使用其真实可获得的前一日历史，而不是被人为重置为0。
    all_feature_wide = build_daily_model_features(
        df_filled_all, existing_cols, reset_first_diff=True
    )
    all_feature_wide = attach_quality_columns(all_feature_wide, observed_gap_mask)
    train_wide = all_feature_wide.reindex(train_filled.index).copy()
    val_wide = all_feature_wide.reindex(val_filled.index).copy()
    transition_wide = all_feature_wide.reindex(transition_filled.index).copy()
    test_wide = all_feature_wide.reindex(test_filled.index).copy()
    all_wide = all_feature_wide.copy()

    export_csv(train_wide, os.path.join(output_dir, "train_clean.csv"))
    export_csv(val_wide, os.path.join(output_dir, "val_clean.csv"))
    export_csv(transition_wide, os.path.join(output_dir, "transition_clean.csv"))
    export_csv(test_wide, os.path.join(output_dir, "test_clean.csv"))
    export_csv(all_wide, os.path.join(output_dir, "all_clean_daily_wide.csv"))
    export_excel(train_wide, os.path.join(output_dir, "train_clean_daily.xlsx"))
    export_excel(val_wide, os.path.join(output_dir, "val_clean_daily.xlsx"))
    export_excel(
        transition_wide, os.path.join(output_dir, "transition_clean_daily.xlsx")
    )
    export_excel(test_wide, os.path.join(output_dir, "test_clean_daily.xlsx"))
    export_excel(all_wide, os.path.join(output_dir, "all_clean_daily_wide.xlsx"))

    # 为验证和测试序列构造提供历史上下文，但不改变各阶段目标日期。
    pre_val_context = train_wide.tail(MODEL_LOOKBACK_DAYS)
    val_with_context = pd.concat([pre_val_context, val_wide], axis=0)
    pre_test_history = pd.concat(
        [train_wide, val_wide, transition_wide], axis=0
    ).tail(MODEL_LOOKBACK_DAYS)
    test_with_context = pd.concat([pre_test_history, test_wide], axis=0)
    export_csv(
        val_with_context,
        os.path.join(output_dir, "val_with_14d_context.csv"),
    )
    export_csv(
        test_with_context,
        os.path.join(output_dir, "test_with_14d_context.csv"),
    )

    print(f"【{station_name} 6/11】正在生成数据质量报告...")
    quality_report = make_quality_report(
        daily_before_impute=daily_mean_raw,
        basic_clean_before_impute=daily_after_basic_clean,
        model_clean_before_impute=after_clean_before_impute,
        train_clean=train_clean,
        val_clean=val_clean,
        transition_clean=transition_clean,
        test_clean=test_clean,
        df_filled_all=df_filled_all,
        daily_count=daily_count,
        cols=existing_cols,
    )
    quality_report.insert(0, "站点", station_name)
    quality_report = quality_report.merge(
        cleaning_removal_report,
        on=["站点", "指标"],
        how="left",
        validate="one_to_one",
    )
    quality_report.to_csv(
        os.path.join(output_dir, "daily_data_quality_report.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    quality_report.to_excel(
        os.path.join(output_dir, "daily_data_quality_report.xlsx"), index=False
    )

    high_missing = quality_report[
        quality_report["日均值阶段缺失率"] >= MISSING_RATE_WARN_THRESHOLD
    ]
    if not high_missing.empty:
        print(f"⚠️ {station_name}以下指标日均值阶段缺失率较高：")
        for _, row in high_missing.iterrows():
            print(f"   - {row['指标']}: {row['日均值阶段缺失率']:.2%}")

    export_thresholds_and_caps(outlier_thresholds, diff_caps, output_dir)



    summary_row = build_station_summary_row(
        station_name=station_name,
        raw_record_count=raw_record_count,
        in_range_record_count=in_range_record_count,
        basic_clean=daily_after_basic_clean,
        model_clean=after_clean_before_impute,
        filled=df_filled_all,
        cols=existing_cols,
        status="成功",
        message="",
        split_range_table=split_range_table,
    )
    print(f"✅ {station_name}处理完成，输出目录：{output_dir}")
    return summary_row


def collect_station_output_tables(
    output_root: str,
    station_names: List[str],
) -> Dict[str, pd.DataFrame]:
    """读取各站点已导出的标准CSV，形成五站点长表。"""
    file_map = {
        "统计特征": "表2_代表性指标统计特征.csv",
        "完整统计特征": "表S5_五站点四指标完整统计特征.csv",
        "时间范围": "训练验证测试时间范围.csv",
        "数据质量": "daily_data_quality_report.csv",
        "清洗剔除": "清洗剔除数量报告.csv",
        "高值保留": "总磷藻密度高值保留报告.csv",
        "窗口质量": "14日输入窗口质量汇总.csv",
    }
    tables: Dict[str, pd.DataFrame] = {}
    for table_name, filename in file_map.items():
        frames: List[pd.DataFrame] = []
        for station_name in station_names:
            path = os.path.join(output_root, sanitize_folder_name(station_name), filename)
            if not os.path.exists(path):
                continue
            frame = pd.read_csv(path, encoding="utf-8-sig")
            if "站点" not in frame.columns:
                frame.insert(0, "站点", station_name)
            frames.append(frame)
        tables[table_name] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return tables


def save_cross_site_long_tables(
    tables: Dict[str, pd.DataFrame],
    detection_limit_report: pd.DataFrame,
    output_root: str,
) -> None:
    """将多站点长表分别导出为CSV和Excel。"""
    export_map = {
        "统计特征": "五站点_四指标统计特征汇总",
        "完整统计特征": "五站点_四指标完整统计特征汇总",
        "时间范围": "五站点_训练验证测试时间范围",
        "数据质量": "五站点_数据质量汇总",
        "清洗剔除": "五站点_清洗剔除数量汇总",
        "高值保留": "五站点_高值保留情况汇总",
        "窗口质量": "五站点_14日输入窗口质量汇总",
    }
    for key, basename in export_map.items():
        frame = tables.get(key, pd.DataFrame())
        if frame.empty:
            continue
        frame.to_csv(
            os.path.join(output_root, f"{basename}.csv"),
            index=False,
            encoding="utf-8-sig",
        )
        frame.to_excel(os.path.join(output_root, f"{basename}.xlsx"), index=False)

    if isinstance(detection_limit_report, pd.DataFrame) and not detection_limit_report.empty:
        target_detection = detection_limit_report.loc[
            detection_limit_report["站点"].isin(TARGET_STATIONS)
        ].copy()
        target_detection.to_csv(
            os.path.join(output_root, "五站点_低于检出限处理汇总.csv"),
            index=False,
            encoding="utf-8-sig",
        )
        target_detection.to_excel(
            os.path.join(output_root, "五站点_低于检出限处理汇总.xlsx"), index=False
        )


def make_table1_station_overview(summary_df: pd.DataFrame) -> pd.DataFrame:
    """根据最新处理结果生成表1，缺失率为四指标基础清洗后缺失率的站点平均值。"""
    code_map = {name: f"S{i+1}" for i, name in enumerate(TARGET_STATIONS)}
    rows = []
    for _, row in summary_df.iterrows():
        station = row["站点"]
        miss_cols = [f"{col}_基础清洗后缺失率" for col in ALL_TARGETS if f"{col}_基础清洗后缺失率" in summary_df.columns]
        values = pd.to_numeric(row[miss_cols], errors="coerce") if miss_cols else pd.Series(dtype=float)
        start, end = row.get("有效起始日期", ""), row.get("有效结束日期", "")
        rows.append({
            "站点编号": code_map.get(station, ""),
            "站点名称": station,
            "实验时间范围": f"{start}—{end}" if start and end else "",
            "日尺度天数/d": int(row.get("日尺度天数", 0)),
            "四指标平均缺失率/%": round(float(values.mean()) * 100, 1) if len(values) and values.notna().any() else np.nan,
        })
    return pd.DataFrame(rows)


def make_quality_control_rules_table() -> pd.DataFrame:
    rows = [
        {"规则类别":"低于检出限","指标":"全部","参数或范围":"<x或≤x按x/2；无具体数值的未检出置为缺失","信息来源":"固定规则"},
        {"规则类别":"运行状态","指标":"全部","参数或范围":"维护、校准、故障和停运记录置为缺失","信息来源":"站点状态字段"},
        {"规则类别":"日尺度聚合","指标":"全部","参数或范围":f"每日有效观测不少于{MIN_OBS_PER_DAY}次时计算日均值","信息来源":"固定规则"},
        {"规则类别":"传感器停滞","指标":"水温","参数或范围":f"{DEAD_SENSOR_WINDOW_DAYS} d窗口；范围≤{DEAD_SENSOR_RANGE_EPS_MAP['水温']}；唯一值≤{DEAD_SENSOR_MAX_UNIQUE_VALUES}","信息来源":"固定规则"},
        {"规则类别":"传感器停滞","指标":"溶解氧","参数或范围":f"{DEAD_SENSOR_WINDOW_DAYS} d窗口；范围≤{DEAD_SENSOR_RANGE_EPS_MAP['溶解氧']}；唯一值≤{DEAD_SENSOR_MAX_UNIQUE_VALUES}","信息来源":"固定规则"},
    ]
    for col,(lo,hi) in PHYSICAL_BOUNDS.items():
        rows.append({"规则类别":"物理边界","指标":col,"参数或范围":f"{lo}—{hi}","信息来源":"固定规则"})
    return pd.DataFrame(rows)


def make_candidate_combination_table() -> pd.DataFrame:
    """生成与阶段2完全一致的20组候选组合及实验编号。"""
    rows=[]
    configs={
      "水温":[("WT-A","MinMaxScaler"),("WT-B","StandardScaler"),("WT-C","RobustScaler"),("WT-D","周期特征+MinMaxScaler"),("WT-E","周期特征+RobustScaler")],
      "溶解氧":[("DO-A","MinMaxScaler"),("DO-B","StandardScaler"),("DO-C","RobustScaler"),("DO-D","周期特征+MinMaxScaler"),("DO-E","周期特征+RobustScaler")],
      "总磷":[("TP-A","MinMaxScaler"),("TP-B","StandardScaler"),("TP-C","RobustScaler"),("TP-D","log1p+MinMaxScaler"),("TP-E","log1p+RobustScaler")],
      "藻密度":[("AD-A","MinMaxScaler"),("AD-B","StandardScaler"),("AD-C","RobustScaler"),("AD-D","log1p+MinMaxScaler"),("AD-E","log1p+RobustScaler")],
    }
    for target,items in configs.items():
        for exp_id,method in items:
            rows.append({"指标":target,"实验编号":exp_id,"候选方案":method,"选择数据":"训练集训练、验证集比较；测试集不参与选择"})
    return pd.DataFrame(rows)


def save_manuscript_tables(summary_df: pd.DataFrame, tables: Dict[str,pd.DataFrame], output_root: str) -> None:
    """按论文及补充材料编号输出表1和S1—S6。"""
    table1=make_table1_station_overview(summary_df)
    table1.to_csv(os.path.join(output_root,"表1_监测站点数据概况.csv"),index=False,encoding="utf-8-sig")
    table1.to_excel(os.path.join(output_root,"表1_监测站点数据概况.xlsx"),index=False)
    quality=tables.get("数据质量",pd.DataFrame()).copy()
    if not quality.empty:
        keep=[c for c in ["站点","指标","基础清洗后插补前有效天数","基础清洗后插补前缺失率"] if c in quality.columns]
        s1=quality[keep].copy()
        if "基础清洗后插补前缺失率" in s1.columns:
            s1["基础清洗后插补前缺失率/%"]=pd.to_numeric(s1.pop("基础清洗后插补前缺失率"),errors="coerce")*100
        s1.to_excel(os.path.join(output_root,"表S1_五站点四指标有效天数与缺失率.xlsx"),index=False)
    make_quality_control_rules_table().to_excel(os.path.join(output_root,"表S2_数据质量控制规则.xlsx"),index=False)
    tables.get("时间范围",pd.DataFrame()).to_excel(os.path.join(output_root,"表S3_固定日期划分.xlsx"),index=False)
    make_candidate_combination_table().to_excel(os.path.join(output_root,"表S4_候选预处理组合与实验编号.xlsx"),index=False)
    tables.get("完整统计特征",pd.DataFrame()).to_excel(os.path.join(output_root,"表S5_五站点四指标完整统计特征.xlsx"),index=False)
    tables.get("窗口质量",pd.DataFrame()).to_excel(os.path.join(output_root,"表S6_模型窗口质量与真实目标日样本统计.xlsx"),index=False)


def save_multi_station_summary(
    summary_df: pd.DataFrame,
    raw_station_df: pd.DataFrame,
    output_root: str,
    cross_site_tables: Optional[Dict[str, pd.DataFrame]] = None,
    detection_limit_report: Optional[pd.DataFrame] = None,
) -> None:
    """保存五站点处理汇总和原始站点识别结果。"""
    ensure_dir(output_root)
    summary_csv = os.path.join(output_root, "五站点处理汇总.csv")
    summary_xlsx = os.path.join(output_root, "五站点处理汇总.xlsx")
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    all_station_names = sorted(
        raw_station_df[STATION_COL].dropna().astype(str).str.strip().unique().tolist()
    )
    all_station_table = pd.DataFrame({"原始文件中的断面名称": all_station_names})
    unprocessed_table = pd.DataFrame({
        "未处理断面名称": [name for name in all_station_names if name not in TARGET_STATIONS]
    })
    target_status_table = pd.DataFrame({
        "目标站点": TARGET_STATIONS,
        "是否在原始文件中": [name in all_station_names for name in TARGET_STATIONS],
    })

    with pd.ExcelWriter(summary_xlsx, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="处理汇总", index=False)
        target_status_table.to_excel(writer, sheet_name="目标站点识别", index=False)
        all_station_table.to_excel(writer, sheet_name="原始站点列表", index=False)
        unprocessed_table.to_excel(writer, sheet_name="未处理站点", index=False)
        if cross_site_tables:
            sheet_map = {
                "统计特征": "统计特征",
                "完整统计特征": "完整统计",
                "时间范围": "时间范围",
                "数据质量": "数据质量",
                "清洗剔除": "清洗剔除",
                "高值保留": "高值保留",
                "窗口质量": "窗口质量",
            }
            for key, sheet_name in sheet_map.items():
                frame = cross_site_tables.get(key, pd.DataFrame())
                if not frame.empty:
                    frame.to_excel(writer, sheet_name=sheet_name, index=False)
        if isinstance(detection_limit_report, pd.DataFrame) and not detection_limit_report.empty:
            target_detection = detection_limit_report.loc[
                detection_limit_report["站点"].isin(TARGET_STATIONS)
            ].copy()
            if not target_detection.empty:
                target_detection.to_excel(writer, sheet_name="检出限处理", index=False)


def preprocess_five_stations(
    raw_file: str = RAW_FILE,
    output_root: str = OUTPUT_DIR,
) -> pd.DataFrame:
    """读取一次原始文件，按配置的五个站点独立处理并分目录保存。"""
    ensure_dir(output_root)

    print("\n" + "=" * 82)
    print("🚀 开始执行：五站点四类指标日尺度预处理")
    print(f"目标站点：{'、'.join(TARGET_STATIONS)}")
    print(f"统一日期范围：[{START_DATE}, {END_DATE})")
    print(
        f"固定7:2:1切分：训练<{TRAIN_END_DATE}；验证<{VAL_END_DATE}；"
        f"测试从{TEST_START_DATE}至{END_DATE}（结束边界不包含；无单独过渡期）"
    )
    print("=" * 82 + "\n")

    df_raw, existing_cols = read_raw_data(raw_file)
    available, missing = validate_target_stations(df_raw)
    print(f"✅ 已识别目标站点：{available}")
    if missing:
        print(f"⚠️ 原始文件中缺失目标站点：{missing}")

    summary_rows: List[Dict[str, Any]] = []
    for station_name in TARGET_STATIONS:
        station_output_dir = os.path.join(output_root, sanitize_folder_name(station_name))
        station_raw_count = int((df_raw[STATION_COL] == station_name).sum())
        if station_name not in available:
            summary_rows.append(build_station_summary_row(
                station_name=station_name,
                raw_record_count=0,
                in_range_record_count=0,
                basic_clean=None,
                model_clean=None,
                filled=None,
                cols=existing_cols,
                status="失败",
                message="原始文件中未找到该断面名称",
            ))
            continue

        try:
            row = preprocess_one_station(
                df_raw=df_raw,
                existing_cols=existing_cols,
                station_name=station_name,
                output_dir=station_output_dir,
            )
        except Exception as exc:
            print(f"❌ {station_name}处理失败：{exc}")
            ensure_dir(station_output_dir)
            error_path = os.path.join(station_output_dir, "处理失败说明.txt")
            with open(error_path, "w", encoding="utf-8") as file:
                file.write(f"站点：{station_name}\n错误：{type(exc).__name__}: {exc}\n")
            row = build_station_summary_row(
                station_name=station_name,
                raw_record_count=station_raw_count,
                in_range_record_count=0,
                basic_clean=None,
                model_clean=None,
                filled=None,
                cols=existing_cols,
                status="失败",
                message=f"{type(exc).__name__}: {exc}",
            )
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    cross_site_tables = collect_station_output_tables(output_root, TARGET_STATIONS)
    detection_limit_report = pd.DataFrame(
        df_raw.attrs.get("detection_limit_report_records", [])
    )
    save_cross_site_long_tables(cross_site_tables, detection_limit_report, output_root)
    save_manuscript_tables(summary_df, cross_site_tables, output_root)
    save_multi_station_summary(
        summary_df,
        df_raw,
        output_root,
        cross_site_tables=cross_site_tables,
        detection_limit_report=detection_limit_report,
    )

    success_count = int((summary_df["处理状态"] == "成功").sum())
    failure_count = int((summary_df["处理状态"] != "成功").sum())
    print("\n" + "=" * 82)
    print(f"✅ 五站点任务结束：成功 {success_count} 个，失败 {failure_count} 个。")
    print(f"根输出目录：{output_root}")
    print(f"汇总文件：{os.path.join(output_root, '五站点处理汇总.xlsx')}")
    print("说明：每个站点独立拟合训练集异常阈值、季节基线、变化上限和插补状态。")
    print(
        "已生成五站点统计特征、时间范围、数据质量、清洗剔除、"
        "高值保留和14日输入窗口质量长表。"
    )
    print("=" * 82)
    return summary_df


def main() -> None:
    preprocess_five_stations(RAW_FILE, OUTPUT_DIR)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n❌ 程序执行失败：{exc}")
        sys.exit(1)
