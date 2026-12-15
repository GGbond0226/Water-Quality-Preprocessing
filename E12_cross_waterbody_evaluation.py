# -*- coding: utf-8 -*-
"""E12: independent cross-waterbody evaluation (WT, DO and TP).
Use the E2 consensus preprocessing strategies, fit scaling parameters and LSTM models locally,
and compare the locked strategy against MinMax scaling across ten fixed seeds.
The original workbook schema and preprocessing are retained; only the three reported
indicators are trained and evaluated. Run after E2.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
import warnings

# 在导入TensorFlow前设置，降低oneDNN计算顺序与GPU算子带来的非确定性。
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

from dataclasses import dataclass, replace
from pathlib import Path
from paths import RAW_CHANGTAN, E12_DIR, LOCKED_RULES
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

try:
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam
    HAS_TENSORFLOW = True
except Exception:
    tf = None
    EarlyStopping = ReduceLROnPlateau = None
    LSTM = Dense = Dropout = Sequential = Adam = None
    HAS_TENSORFLOW = False

warnings.filterwarnings("ignore")


# =============================================================================
# 0. 用户配置区：正式运行前优先修改
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

# 原始 Excel/CSV 路径。截图中的文件名为“坝口2012-2018.xlsx”。
RAW_FILE = RAW_CHANGTAN

# Excel 工作表。截图显示“2012-2018数据统合”，若该文字确为工作表名可直接填写；
# 不确定时保持 0，读取第一个工作表。
EXCEL_SHEET_NAME: str | int = "2012-2018数据统合"

# 输出目录。
OUTPUT_ROOT = E12_DIR

# 水库/监测点名称，仅用于输出标识。
EXTERNAL_SITE_NAME = "坝口"

# E2 规则文件：默认使用 E2 输出目录，也可显式指定。
E2_RULE_JSON = LOCKED_RULES

# E2 文件不存在时是否允许使用当前论文结果中的固定共识规则。
# 当前共识：WT-C、DO-C、TP-B、AD-B。
# 正式投稿结果建议优先读取真实 E2 JSON；回退值只用于避免路径未设置时无法运行。
ALLOW_FALLBACK_CONSENSUS = False

# 原始列名自动识别失败时，在此填写精确列名；None 表示自动识别。
COLUMN_OVERRIDES: Dict[str, Optional[str]] = {
    "时间": "DATA",
    "水温": "水温(℃)",
    "溶解氧": "溶解氧(mg/L)",
    "总磷": "总磷(mg/L)",
    "绿藻": "绿藻(ug/L)",
    "蓝藻": "蓝藻(ug/L)",
    "隐藻": "隐藻(ug/L)",
}

# 可选状态列。原始表没有时保持空列表。
STATUS_COLUMNS: List[str] = []
INVALID_STATUS_KEYWORDS = ["维护", "校准", "故障", "停运", "检修", "异常", "无效"]

# 藻类单位必须依据原始数据说明填写。截图中三种藻类均为 ug/L。
ALGAE_TARGETS = ["绿藻", "蓝藻", "隐藻"]
ALGAE_UNITS: Dict[str, str] = {
    "绿藻": "ug/L",
    "蓝藻": "ug/L",
    "隐藻": "ug/L",
}

# 藻类上限必须结合单位设置。None 表示只剔除负值，不设置人为上限。
ALGAE_PHYSICAL_MAX: Dict[str, Optional[float]] = {
    "绿藻": None,
    "蓝藻": None,
    "隐藻": None,
}

# MAPE 排除接近 0 分母的阈值。三种藻类单位为 ug/L，默认不计算 MAPE，避免近零值造成误导。
ALGAE_MAPE_THRESHOLDS: Dict[str, Optional[float]] = {
    "绿藻": None,
    "蓝藻": None,
    "隐藻": None,
}

# 时间顺序切分，与白洋淀主实验保持 70%/20%/10%。
TRAIN_RATIO = 0.70
VAL_RATIO = 0.20
TEST_RATIO = 0.10

# 4 h 数据质量控制与日聚合参数。
DUPLICATE_KEEP = "last"
MIN_VALID_COUNT_PER_DAY = 3
EXPECTED_COUNT_PER_DAY = 6
AGGREGATION_METHOD = "mean"

# 与白洋淀阶段1一致：仅对日尺度水温、溶解氧执行4 d低变幅停滞检测。
GROUP_A_SENSOR = ["水温", "溶解氧"]
GROUP_B_SKEWED_CLEANING = ["总磷", "绿藻", "蓝藻", "隐藻"]
DEAD_SENSOR_WINDOW_DAYS = 4
DEAD_SENSOR_RANGE_EPS_MAP = {"水温": 0.05, "溶解氧": 0.02}
DEAD_SENSOR_MAX_UNIQUE_VALUES = 2

# 与白洋淀阶段1一致的分层因果插补参数。
SHORT_GAP_DAYS = 3
LONG_GAP_DAYS = 7
SHORT_BASE_WEIGHT_NORMAL = 0.15
SHORT_BASE_WEIGHT_SKEWED = 0.25
MEDIUM_BASE_WEIGHT_START = 0.35
MEDIUM_BASE_WEIGHT_END = 0.90
HIGH_VALUE_REFERENCE_QUANTILE = 0.90

# 低于检出限值处理规则：<x 或 <=x 按x/2；无数值“未检出”置缺失。
BELOW_DETECTION_LIMIT_POLICY = "half"
NON_DETECT_WITHOUT_LIMIT_POLICY = "missing"

# 主实验建模参数。
LOOKBACK_DAYS = 14
FORECAST_HORIZON = 1
DEFAULT_EPOCHS = 180
DEFAULT_PATIENCE = 15
REDUCE_LR_PATIENCE = 6
BATCH_SIZE = 16
LEARNING_RATE = 5e-4
DROPOUT = 0.15
LSTM_UNITS_1 = 64
LSTM_UNITS_2 = 32
VERBOSE_FIT = 0

MULTI_SEEDS = [42, 1234, 2024, 2025, 3407, 5101, 6203, 7319, 8423, 9539]

# 输入窗口质量与训练样本权重，与主实验一致。
MIN_INPUT_COMPLETENESS = 0.80
MAX_INPUT_GAP_DAYS = 7
OBSERVED_WEIGHT = 1.0
SHORT_GAP_MAX = 3
SHORT_GAP_WEIGHT = 0.30
MEDIUM_GAP_MAX = 7
MEDIUM_GAP_WEIGHT = 0.10
LONG_GAP_WEIGHT = 0.0

# 物理范围。三种藻类上限由 ALGAE_PHYSICAL_MAX 控制。
PHYSICAL_BOUNDS: Dict[str, Tuple[float, Optional[float]]] = {
    "水温": (0.0, 45.0),
    "溶解氧": (0.0, 30.0),
    "总磷": (0.0, 3.0),
    "绿藻": (0.0, ALGAE_PHYSICAL_MAX["绿藻"]),
    "蓝藻": (0.0, ALGAE_PHYSICAL_MAX["蓝藻"]),
    "隐藻": (0.0, ALGAE_PHYSICAL_MAX["隐藻"]),
}

# 不在4 h尺度对所有指标执行“连续相同值”删除，避免误删真实低波动和藻类过程。
# 停滞检测仅使用上面的日尺度WT/DO固定规则。

MAPE_THRESHOLDS: Dict[str, Optional[float]] = {
    "水温": 1e-6,
    "溶解氧": 1e-6,
    "总磷": 0.001,
    "绿藻": ALGAE_MAPE_THRESHOLDS["绿藻"],
    "蓝藻": ALGAE_MAPE_THRESHOLDS["蓝藻"],
    "隐藻": ALGAE_MAPE_THRESHOLDS["隐藻"],
}

# 白洋淀主实验中总磷采用 log1p 时先乘 1000；藻密度/三种藻类直接 log1p。
LOG_SCALE_FACTOR = {
    "水温": 1.0,
    "溶解氧": 1.0,
    "总磷": 1000.0,
    "绿藻": 1.0,
    "蓝藻": 1.0,
    "隐藻": 1.0,
}

# 新水库变量与白洋淀 E2 指标规则的映射。三种藻类均映射到白洋淀“藻密度”规则。
RULE_TARGET_MAP = {
    "水温": "水温",
    "溶解氧": "溶解氧",
    "总磷": "总磷",
    "绿藻": "藻密度",
    "蓝藻": "藻密度",
    "隐藻": "藻密度",
}

BASELINE_IDS = {
    "水温": "WT-A",
    "溶解氧": "DO-A",
    "总磷": "TP-A",
    "绿藻": "AD-A",
    "蓝藻": "AD-A",
    "隐藻": "AD-A",
}

FALLBACK_CONSENSUS_RULES = {
    "水温": "WT-C",
    "溶解氧": "DO-C",
    "总磷": "TP-B",
    "藻密度": "AD-B",
}

# 表头别名。先匹配 COLUMN_OVERRIDES，再精确/规范化匹配这些别名。
COLUMN_ALIASES: Dict[str, List[str]] = {
    "时间": [
        "DATA", "Date", "date", "datetime", "Datetime",
        "监测时间", "时间", "日期", "采样时间",
    ],
    "水温": [
        "水温(℃)", "水温（℃）", "水温", "Water Temperature",
        "water temperature", "WT", "Temp", "Temperature",
    ],
    "溶解氧": [
        "溶解氧", "溶解氧(mg/L)", "溶解氧（mg/L）",
        "溶氧", "溶氧(mg/L)", "DO", "Dissolved Oxygen",
    ],
    "总磷": [
        "总磷", "总磷(mg/L)", "总磷（mg/L）", "TP", "Total Phosphorus",
    ],
    "绿藻": [
        "绿藻(ug/L)", "绿藻（ug/L）", "绿藻", "绿藻浓度", "绿藻密度",
        "Green algae", "Chlorophyta",
    ],
    "蓝藻": [
        "蓝藻(ug/L)", "蓝藻（ug/L）", "蓝藻", "蓝藻浓度", "蓝藻密度",
        "Cyanobacteria", "Blue-green algae",
    ],
    "隐藻": [
        "隐藻(ug/L)", "隐藻（ug/L）", "隐藻", "隐藻浓度", "隐藻密度",
        "Cryptophyta", "Cryptomonads",
    ],
}

TARGETS = ["水温", "溶解氧", "总磷", "绿藻", "蓝藻", "隐藻"]
REPORTED_TARGETS = ["水温", "溶解氧", "总磷"]
MISSING_MARKERS = [
    "", " ", "--", "---", "NA", "N/A", "null", "None",
    "缺测", "故障", "停运",
]


# =============================================================================
# 1. 实验配置对象与候选方案
# =============================================================================

@dataclass(frozen=True)
class ExperimentSpec:
    exp_id: str
    source_target: str
    external_target: str
    indicator_type: str
    method: str
    scaler: str = "minmax"
    use_log1p: bool = False
    use_time_features: bool = False
    horizon: int = FORECAST_HORIZON


def source_candidate_specs(horizon: int = FORECAST_HORIZON) -> Dict[str, ExperimentSpec]:
    """复现白洋淀 E1 的 20 个候选配置。external_target 暂用 source_target。"""
    specs = [
        ExperimentSpec("WT-A", "水温", "水温", "连续周期型", "MinMaxScaler", "minmax", horizon=horizon),
        ExperimentSpec("WT-B", "水温", "水温", "连续周期型", "StandardScaler", "standard", horizon=horizon),
        ExperimentSpec("WT-C", "水温", "水温", "连续周期型", "RobustScaler", "robust", horizon=horizon),
        ExperimentSpec("WT-D", "水温", "水温", "连续周期型", "周期特征+MinMax", "minmax", use_time_features=True, horizon=horizon),
        ExperimentSpec("WT-E", "水温", "水温", "连续周期型", "周期特征+RobustScaler", "robust", use_time_features=True, horizon=horizon),

        ExperimentSpec("DO-A", "溶解氧", "溶解氧", "周期波动型", "MinMaxScaler", "minmax", horizon=horizon),
        ExperimentSpec("DO-B", "溶解氧", "溶解氧", "周期波动型", "StandardScaler", "standard", horizon=horizon),
        ExperimentSpec("DO-C", "溶解氧", "溶解氧", "周期波动型", "RobustScaler", "robust", horizon=horizon),
        ExperimentSpec("DO-D", "溶解氧", "溶解氧", "周期波动型", "周期特征+MinMax", "minmax", use_time_features=True, horizon=horizon),
        ExperimentSpec("DO-E", "溶解氧", "溶解氧", "周期波动型", "周期特征+RobustScaler", "robust", use_time_features=True, horizon=horizon),

        ExperimentSpec("TP-A", "总磷", "总磷", "小值长尾型", "MinMaxScaler", "minmax", horizon=horizon),
        ExperimentSpec("TP-B", "总磷", "总磷", "小值长尾型", "StandardScaler", "standard", horizon=horizon),
        ExperimentSpec("TP-C", "总磷", "总磷", "小值长尾型", "RobustScaler", "robust", horizon=horizon),
        ExperimentSpec("TP-D", "总磷", "总磷", "小值长尾型", "log1p+MinMax", "minmax", use_log1p=True, horizon=horizon),
        ExperimentSpec("TP-E", "总磷", "总磷", "小值长尾型", "log1p+RobustScaler", "robust", use_log1p=True, horizon=horizon),

        ExperimentSpec("AD-A", "藻密度", "藻密度", "强偏态高变异型", "MinMaxScaler", "minmax", horizon=horizon),
        ExperimentSpec("AD-B", "藻密度", "藻密度", "强偏态高变异型", "StandardScaler", "standard", horizon=horizon),
        ExperimentSpec("AD-C", "藻密度", "藻密度", "强偏态高变异型", "RobustScaler", "robust", horizon=horizon),
        ExperimentSpec("AD-D", "藻密度", "藻密度", "强偏态高变异型", "log1p+MinMax", "minmax", use_log1p=True, horizon=horizon),
        ExperimentSpec("AD-E", "藻密度", "藻密度", "强偏态高变异型", "log1p+RobustScaler", "robust", use_log1p=True, horizon=horizon),
    ]
    return {spec.exp_id: spec for spec in specs}


def external_spec(exp_id: str, external_target: str) -> ExperimentSpec:
    specs = source_candidate_specs()
    if exp_id not in specs:
        raise KeyError(f"E2规则中的实验编号不存在：{exp_id}")
    source = specs[exp_id]
    expected_source = RULE_TARGET_MAP[external_target]
    if source.source_target != expected_source:
        raise ValueError(
            f"规则指标不匹配：外部指标{external_target}应映射到{expected_source}，"
            f"但{exp_id}属于{source.source_target}。"
        )
    return replace(source, external_target=external_target)


# =============================================================================
# 2. 通用辅助函数
# =============================================================================

def ensure_dir(path: Path | str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_json(path: Path | str, data: Any) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        last_error: Optional[Exception] = None
        for encoding in ("utf-8-sig", "utf-8", "gbk"):
            try:
                return pd.read_csv(path, encoding=encoding)
            except UnicodeDecodeError as exc:
                last_error = exc
        raise UnicodeError(f"无法识别CSV编码：{path}；最后错误：{last_error}")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=EXCEL_SHEET_NAME)
    raise ValueError(f"仅支持CSV/XLSX/XLS，当前格式：{suffix}")


def normalize_column_name(name: Any) -> str:
    text = str(name).strip().lower()
    replacements = {
        "（": "(", "）": ")", "℃": "c", "°c": "c",
        "毫克/升": "mg/l", "cells": "cell",
        " ": "", "_": "", "-": "",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def resolve_one_column(columns: Iterable[Any], logical_name: str) -> str:
    columns = [str(c).strip() for c in columns]
    override = COLUMN_OVERRIDES.get(logical_name)
    if override:
        if override not in columns:
            raise KeyError(
                f"COLUMN_OVERRIDES指定的{logical_name}列不存在：{override}\n"
                f"实际列名：{columns}"
            )
        return override

    alias_norm = {normalize_column_name(a) for a in COLUMN_ALIASES[logical_name]}
    exact = [c for c in columns if normalize_column_name(c) in alias_norm]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(f"{logical_name}匹配到多个列：{exact}，请在COLUMN_OVERRIDES中指定。")

    # 仅在精确匹配失败后进行包含关系匹配。
    contains = []
    for col in columns:
        col_norm = normalize_column_name(col)
        if any(alias and alias in col_norm for alias in alias_norm):
            contains.append(col)
    contains = list(dict.fromkeys(contains))
    if len(contains) == 1:
        return contains[0]
    if len(contains) > 1:
        raise ValueError(f"{logical_name}模糊匹配到多个列：{contains}，请手工指定。")
    raise KeyError(
        f"未识别{logical_name}列。候选别名：{COLUMN_ALIASES[logical_name]}\n"
        f"实际列名：{columns}"
    )


def resolve_columns(raw: pd.DataFrame) -> Dict[str, str]:
    cleaned_columns = raw.columns.astype(str).str.strip().tolist()
    mapping = {name: resolve_one_column(cleaned_columns, name) for name in ["时间", *TARGETS]}
    if len(set(mapping.values())) != len(mapping):
        raise ValueError(f"不同逻辑字段映射到同一原始列：{mapping}")
    return mapping


def validate_settings() -> None:
    if DUPLICATE_KEEP not in {"first", "last"}:
        raise ValueError("DUPLICATE_KEEP只能为first或last。")
    if AGGREGATION_METHOD not in {"mean", "median"}:
        raise ValueError("AGGREGATION_METHOD只能为mean或median。")
    if MIN_VALID_COUNT_PER_DAY < 1:
        raise ValueError("MIN_VALID_COUNT_PER_DAY必须>=1。")
    if EXPECTED_COUNT_PER_DAY < MIN_VALID_COUNT_PER_DAY:
        raise ValueError("EXPECTED_COUNT_PER_DAY不能小于MIN_VALID_COUNT_PER_DAY。")
    if DEAD_SENSOR_WINDOW_DAYS < 2:
        raise ValueError("DEAD_SENSOR_WINDOW_DAYS必须>=2。")
    if set(GROUP_A_SENSOR) != {"水温", "溶解氧"}:
        raise ValueError("日尺度停滞检测只能应用于水温和溶解氧。")
    if not np.isclose(TRAIN_RATIO + VAL_RATIO + TEST_RATIO, 1.0):
        raise ValueError("TRAIN_RATIO+VAL_RATIO+TEST_RATIO必须等于1。")
    if not (0 < TRAIN_RATIO < 1 and 0 < VAL_RATIO < 1 and 0 < TEST_RATIO < 1):
        raise ValueError("三个切分比例必须均位于(0,1)。")
    if LOOKBACK_DAYS < 2 or FORECAST_HORIZON < 1:
        raise ValueError("LOOKBACK_DAYS>=2且FORECAST_HORIZON>=1。")
    for algae in ALGAE_TARGETS:
        if ALGAE_PHYSICAL_MAX.get(algae) is None:
            print(f"⚠️ {algae}未设置物理上限；当前仅剔除负值。请根据单位和仪器量程核对。")
        if ALGAE_MAPE_THRESHOLDS.get(algae) is None:
            print(f"⚠️ {algae}MAPE阈值未设置；该指标MAPE将输出NaN，避免近零值造成误导。")


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    random.seed(seed)
    np.random.seed(seed)
    if HAS_TENSORFLOW:
        try:
            tf.keras.utils.set_random_seed(seed)
            tf.config.experimental.enable_op_determinism()
        except Exception:
            tf.random.set_seed(seed)


def clear_session() -> None:
    if HAS_TENSORFLOW:
        tf.keras.backend.clear_session()
    gc.collect()


# =============================================================================
# 3. 原始4 h数据质量控制、日尺度清洗与分层因果插补
# =============================================================================

def _normalize_measurement_text(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    text = text.str.replace(",", "", regex=False)
    text = text.str.replace("＜", "<", regex=False)
    text = text.str.replace("≤", "<=", regex=False)
    text = text.str.replace("小于等于", "<=", regex=False)
    text = text.str.replace("小于", "<", regex=False)
    return text


def parse_numeric_series(series: pd.Series) -> Tuple[pd.Series, Dict[str, int]]:
    """解析监测值，并与白洋淀阶段1一致处理低于检出限记录。"""
    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce").astype(float)
        return values, {"低于检出限数值记录数": 0, "未检出无数值记录数": 0, "无法数值化记录数": 0}

    text = _normalize_measurement_text(series)
    exact_missing_tokens = {
        "", "--", "—", "-", "未检出", "无", "nan", "NaN", "None",
        "null", "NULL", "ND", "N.D.", "低于检出限", "缺测", "故障", "停运",
    }
    exact_missing = text.isin(exact_missing_tokens) | text.isna()
    extracted = text.str.extract(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", expand=False)
    values = pd.to_numeric(extracted, errors="coerce")
    starts_with_limit = text.str.match(r"^\s*<=?\s*[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", na=False)
    numeric_nondetect = text.str.contains(r"未检出|低于检出限", na=False, regex=True) & values.notna()
    below_limit = starts_with_limit | numeric_nondetect

    if BELOW_DETECTION_LIMIT_POLICY == "half":
        values.loc[below_limit] = values.loc[below_limit] / 2.0
    elif BELOW_DETECTION_LIMIT_POLICY == "limit":
        pass
    elif BELOW_DETECTION_LIMIT_POLICY == "missing":
        values.loc[below_limit] = np.nan
    else:
        raise ValueError("BELOW_DETECTION_LIMIT_POLICY仅支持half、limit或missing。")

    if NON_DETECT_WITHOUT_LIMIT_POLICY == "missing":
        values.loc[exact_missing] = np.nan
    else:
        raise ValueError("NON_DETECT_WITHOUT_LIMIT_POLICY当前仅支持missing。")

    unable = text.notna() & ~exact_missing & values.isna()
    report = {
        "低于检出限数值记录数": int(below_limit.sum()),
        "未检出无数值记录数": int(exact_missing.sum()),
        "无法数值化记录数": int(unable.sum()),
    }
    return values.astype(float), report


def standardize_raw(raw: pd.DataFrame, mapping: Dict[str, str]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    out = raw.copy()
    out.columns = out.columns.astype(str).str.strip()
    selected_columns = list(dict.fromkeys(list(mapping.values()) + STATUS_COLUMNS))
    missing_status = [c for c in STATUS_COLUMNS if c not in out.columns]
    if missing_status:
        raise KeyError(f"配置的状态列不存在：{missing_status}")
    out = out[selected_columns].copy()
    rename = {mapping["时间"]: "监测时间"}
    rename.update({mapping[target]: target for target in TARGETS})
    out = out.rename(columns=rename)

    raw_rows = len(out)
    out["监测时间"] = pd.to_datetime(out["监测时间"], errors="coerce")
    invalid_time = int(out["监测时间"].isna().sum())
    out = out.dropna(subset=["监测时间"]).sort_values("监测时间", kind="mergesort")
    duplicate_rows = int(out.duplicated(subset=["监测时间"], keep=False).sum())
    out = out.drop_duplicates(subset=["监测时间"], keep=DUPLICATE_KEEP).reset_index(drop=True)

    parse_reports: Dict[str, Any] = {}
    for target in TARGETS:
        parsed, report = parse_numeric_series(out[target])
        out[target] = parsed
        parse_reports[target] = report

    report = {
        "原始行数": raw_rows,
        "无法解析时间行数": invalid_time,
        "重复时间涉及行数": duplicate_rows,
        "清洗后唯一时间行数": len(out),
        "开始时间": out["监测时间"].min(),
        "结束时间": out["监测时间"].max(),
        "检出限与数值解析": parse_reports,
    }
    return out, report


def status_invalid_mask(df: pd.DataFrame) -> pd.Series:
    mask = pd.Series(False, index=df.index)
    for col in STATUS_COLUMNS:
        text = df[col].fillna("").astype(str)
        for keyword in INVALID_STATUS_KEYWORDS:
            mask |= text.str.contains(keyword, case=False, regex=False)
    return mask


def _bounds_for_math(target: str) -> Tuple[float, float]:
    low, high = PHYSICAL_BOUNDS[target]
    return float(low), float(high) if high is not None else float("inf")


def clip_predictions_to_physical_bounds(values: np.ndarray, target: str) -> np.ndarray:
    low, high = PHYSICAL_BOUNDS[target]
    arr = np.asarray(values, dtype=float)
    if high is None:
        return np.maximum(arr, float(low))
    return np.clip(arr, float(low), float(high))


def _clip_scalar_to_physical_bounds(value: float, target: str) -> float:
    return float(clip_predictions_to_physical_bounds(np.asarray([value]), target)[0])


def apply_physical_qc(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    out = df.copy()
    invalid_status = status_invalid_mask(out)
    report: Dict[str, Any] = {"状态无效行数": int(invalid_status.sum())}
    for target in TARGETS:
        values = pd.to_numeric(out[target], errors="coerce")
        low, high = PHYSICAL_BOUNDS[target]
        invalid = values.notna() & (values < low)
        if high is not None:
            invalid |= values.notna() & (values > high)
        combined = invalid_status | invalid
        out[f"{target}_qc_physical_invalid"] = invalid.astype(int)
        out[f"{target}_qc_status_invalid"] = invalid_status.astype(int)
        out.loc[combined, target] = np.nan
        report[f"{target}_物理范围无效数"] = int(invalid.sum())
        report[f"{target}_范围控制后有效数"] = int(out[target].notna().sum())
    return out, report


def aggregate_daily(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    source = df.copy()
    source["监测时间"] = pd.to_datetime(source["监测时间"], errors="coerce")
    source = source.dropna(subset=["监测时间"]).sort_values("监测时间")
    if source.empty:
        raise ValueError("质量控制后没有可用于日聚合的记录。")

    source["日期"] = source["监测时间"].dt.floor("D")
    full_dates = pd.date_range(source["日期"].min(), source["日期"].max(), freq="D")
    observed = pd.DataFrame(index=full_dates)
    quality = pd.DataFrame(index=full_dates)
    report: Dict[str, Any] = {"开始日期": full_dates.min(), "结束日期": full_dates.max(), "自然日数": len(full_dates)}

    for target in TARGETS:
        values = pd.to_numeric(source[target], errors="coerce")
        valid_count = values.notna().groupby(source["日期"]).sum().reindex(full_dates, fill_value=0).astype(int)
        grouped = values.groupby(source["日期"])
        aggregated = grouped.mean().reindex(full_dates) if AGGREGATION_METHOD == "mean" else grouped.median().reindex(full_dates)
        accepted = valid_count >= MIN_VALID_COUNT_PER_DAY
        observed[target] = aggregated.where(accepted, np.nan)
        quality[f"{target}_valid_count"] = valid_count
        quality[f"{target}_coverage"] = (valid_count / float(EXPECTED_COUNT_PER_DAY)).clip(upper=1.0)
        report[f"{target}_有效日数"] = int(accepted.sum())
        report[f"{target}_日尺度缺失率"] = float(1.0 - accepted.mean())

    # 与白洋淀阶段1一致：删除所有目标均为空的首尾日期，保留有效期内部完整时间轴。
    any_observed = observed[TARGETS].notna().any(axis=1)
    if not bool(any_observed.any()):
        raise ValueError("六个目标在整个时间范围内均无有效日尺度观测。")
    first_valid = any_observed[any_observed].index[0]
    last_valid = any_observed[any_observed].index[-1]
    observed = observed.loc[first_valid:last_valid].copy()
    quality = quality.reindex(observed.index).copy()
    observed.index.name = quality.index.name = "监测时间"
    report["裁剪后开始日期"] = first_valid
    report["裁剪后结束日期"] = last_valid
    report["裁剪后自然日数"] = len(observed)
    return observed, quality, report


def chronological_split(index: pd.DatetimeIndex) -> Tuple[pd.Series, Dict[str, Any]]:
    if len(index) < 100:
        raise ValueError("日尺度数据不足100天，无法进行稳定的70/20/10切分。")
    ordered = pd.DatetimeIndex(index).sort_values()
    n = len(ordered)
    train_n = int(np.floor(n * TRAIN_RATIO))
    val_n = int(np.floor(n * VAL_RATIO))
    test_n = n - train_n - val_n
    if min(train_n, val_n, test_n) < LOOKBACK_DAYS + FORECAST_HORIZON + 5:
        raise ValueError(f"切分后样本过少：train={train_n}, val={val_n}, test={test_n}。")
    labels = pd.Series("test", index=ordered, dtype=object)
    labels.iloc[:train_n] = "train"
    labels.iloc[train_n:train_n + val_n] = "val"
    info = {
        "总自然日数": n,
        "训练日数": train_n,
        "验证日数": val_n,
        "测试日数": test_n,
        "训练开始": ordered[0],
        "训练结束": ordered[train_n - 1],
        "验证开始": ordered[train_n],
        "验证结束": ordered[train_n + val_n - 1],
        "测试开始": ordered[train_n + val_n],
        "测试结束": ordered[-1],
        "训练比例": train_n / n,
        "验证比例": val_n / n,
        "测试比例": test_n / n,
        "说明": "与白洋淀相同的时间顺序7:2:1原则；因监测时期不同，使用数据集特定日历边界。",
    }
    labels.index.name = "监测时间"
    return labels, info


def _contiguous_true_runs(mask: pd.Series) -> List[Tuple[pd.Timestamp, pd.Timestamp, int]]:
    runs: List[Tuple[pd.Timestamp, pd.Timestamp, int]] = []
    start: Optional[pd.Timestamp] = None
    previous: Optional[pd.Timestamp] = None
    length = 0
    for ts, flag in mask.astype(bool).items():
        if flag:
            if start is None:
                start = pd.Timestamp(ts)
                length = 1
            else:
                length += 1
            previous = pd.Timestamp(ts)
        elif start is not None:
            runs.append((start, previous if previous is not None else start, length))
            start = previous = None
            length = 0
    if start is not None:
        runs.append((start, previous if previous is not None else start, length))
    return runs


def apply_low_variability_sensor_rule_daily(
    df: pd.DataFrame,
    cols: List[str],
) -> Tuple[pd.DataFrame, Dict[str, int], pd.DataFrame]:
    """完全复现白洋淀阶段1：只对WT/DO进行日尺度4 d低变幅停滞检测。"""
    out = df.copy()
    removed_counts: Dict[str, int] = {col: 0 for col in cols}
    detail_rows: List[Dict[str, Any]] = []

    for col in GROUP_A_SENSOR:
        if col not in cols or col not in out.columns:
            continue
        eps = float(DEAD_SENSOR_RANGE_EPS_MAP[col])
        series = out[col]
        rolling_range = series.rolling(DEAD_SENSOR_WINDOW_DAYS, min_periods=DEAD_SENSOR_WINDOW_DAYS).max() - series.rolling(DEAD_SENSOR_WINDOW_DAYS, min_periods=DEAD_SENSOR_WINDOW_DAYS).min()
        full_window = series.notna().rolling(DEAD_SENSOR_WINDOW_DAYS, min_periods=DEAD_SENSOR_WINDOW_DAYS).sum() == DEAD_SENSOR_WINDOW_DAYS
        rolling_unique = series.rolling(DEAD_SENSOR_WINDOW_DAYS, min_periods=DEAD_SENSOR_WINDOW_DAYS).apply(
            lambda values: float(pd.Series(values).nunique(dropna=True)), raw=False
        )
        stalled_window = full_window & (rolling_range <= eps) & (rolling_unique <= DEAD_SENSOR_MAX_UNIQUE_VALUES)
        flagged_end_positions = np.flatnonzero(stalled_window.to_numpy())
        mask = pd.Series(False, index=out.index)
        for end_pos in flagged_end_positions:
            start_pos = max(0, int(end_pos) - DEAD_SENSOR_WINDOW_DAYS + 1)
            mask.iloc[start_pos:int(end_pos) + 1] = True
        newly_removed = mask & out[col].notna()
        removed_counts[col] = int(newly_removed.sum())
        for start_ts, end_ts, n_days in _contiguous_true_runs(newly_removed):
            detail_rows.append({
                "指标": col,
                "开始日期": start_ts,
                "结束日期": end_ts,
                "置空日数": n_days,
                "规则": f"{DEAD_SENSOR_WINDOW_DAYS}d范围≤{eps:g}且唯一值≤{DEAD_SENSOR_MAX_UNIQUE_VALUES}",
            })
        out.loc[mask, col] = np.nan
    return out, removed_counts, pd.DataFrame(detail_rows)


def fit_outlier_thresholds(train_df: pd.DataFrame, cols: List[str]) -> Dict[str, Tuple[float, float]]:
    """仅用训练集拟合异常阈值，与白洋淀阶段1同口径。"""
    thresholds: Dict[str, Tuple[float, float]] = {}
    for col in cols:
        physical_low, physical_high = _bounds_for_math(col)
        s = pd.to_numeric(train_df[col], errors="coerce").dropna()
        if s.empty:
            raise ValueError(f"{col}训练期没有真实观测，无法拟合异常阈值。")
        if col in GROUP_A_SENSOR:
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = max(float(q3 - q1), 0.1)
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        else:
            s_log = np.log1p(s.clip(lower=0))
            q1_log, q3_log = s_log.quantile(0.25), s_log.quantile(0.75)
            iqr_log = max(float(q3_log - q1_log), 0.8)
            # TP与藻类高值是研究对象，使用与白洋淀相同的宽松6×log-IQR。
            low = np.expm1(q1_log - 6.0 * iqr_log)
            high = np.expm1(q3_log + 6.0 * iqr_log)
        thresholds[col] = (float(max(low, physical_low)), float(min(high, physical_high)))
    return thresholds


def apply_outlier_thresholds_with_counts(
    df: pd.DataFrame,
    thresholds: Dict[str, Tuple[float, float]],
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    out = df.copy()
    removed: Dict[str, int] = {}
    for col, (low, high) in thresholds.items():
        mask = out[col].notna() & ((out[col] < low) | (out[col] > high))
        removed[col] = int(mask.sum())
        out.loc[mask, col] = np.nan
    return out, removed


def make_high_value_preservation_report(
    train_reference: pd.DataFrame,
    before_clean: pd.DataFrame,
    after_clean: pd.DataFrame,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for col in GROUP_B_SKEWED_CLEANING:
        train_values = train_reference[col].dropna()
        threshold = float(train_values.quantile(HIGH_VALUE_REFERENCE_QUANTILE)) if not train_values.empty else np.nan
        before_mask = before_clean[col].notna() & (before_clean[col] > threshold)
        retained = before_mask & after_clean[col].notna()
        before_n = int(before_mask.sum())
        after_n = int(retained.sum())
        rows.append({
            "指标": col,
            "高值阈值来源": f"训练集Q{int(HIGH_VALUE_REFERENCE_QUANTILE*100)}",
            "高值阈值": threshold,
            "清洗前高值天数": before_n,
            "清洗后保留高值天数": after_n,
            "被异常阈值删除的高值天数": before_n - after_n,
            "高值保留率": after_n / before_n if before_n else np.nan,
        })
    return pd.DataFrame(rows)


@dataclass
class BaselineModel:
    log_space: bool
    month_median: pd.Series
    global_median: float


def fit_baseline_models(train_df: pd.DataFrame, cols: List[str]) -> Dict[str, BaselineModel]:
    models: Dict[str, BaselineModel] = {}
    month = pd.Series(train_df.index.month, index=train_df.index, name="month")
    for col in cols:
        log_space = col in GROUP_B_SKEWED_CLEANING
        raw = pd.to_numeric(train_df[col], errors="coerce")
        transformed = np.log1p(raw.clip(lower=0)) if log_space else raw
        temp = pd.DataFrame({"value": transformed, "month": month}).dropna(subset=["value"])
        if temp.empty:
            raise ValueError(f"{col}训练期没有真实观测，无法拟合季节基线。")
        models[col] = BaselineModel(
            log_space=log_space,
            month_median=temp.groupby("month")["value"].median(),
            global_median=float(temp["value"].median()),
        )
    return models


def make_baseline_frame(index: pd.DatetimeIndex, models: Dict[str, BaselineModel]) -> pd.DataFrame:
    baseline = pd.DataFrame(index=index)
    for col, model in models.items():
        values: List[float] = []
        for ts in index:
            value = model.month_median.get(pd.Timestamp(ts).month, np.nan)
            if pd.isna(value):
                value = model.global_median
            values.append(float(np.expm1(value) if model.log_space else value))
        baseline[col] = values
    return baseline


def fit_diff_caps(train_df: pd.DataFrame, cols: List[str]) -> Dict[str, float]:
    caps: Dict[str, float] = {}
    for col in cols:
        s = pd.to_numeric(train_df[col], errors="coerce")
        if col in GROUP_B_SKEWED_CLEANING:
            s = np.log1p(s.clip(lower=0))
        valid = s.notna()
        consecutive_valid = valid & valid.shift(1, fill_value=False).astype(bool)
        diffs = s.diff().abs()[consecutive_valid].dropna()
        if diffs.empty:
            cap = 1e-8
        else:
            cap = float(diffs.quantile(0.99))
            if not np.isfinite(cap) or cap <= 0:
                cap = max(float(diffs.median()), 1e-8)
        caps[col] = float(max(cap, 1e-8))
    return caps


def _to_working_space(value: float, col: str) -> float:
    return float(np.log1p(max(value, 0.0))) if col in GROUP_B_SKEWED_CLEANING else float(value)


def _from_working_space(value: float, col: str) -> float:
    return float(np.expm1(value)) if col in GROUP_B_SKEWED_CLEANING else float(value)


def initialize_causal_state(cols: List[str]) -> Dict[str, Dict[str, object]]:
    return {col: {"history": [], "gap_run_len": 0} for col in cols}


def _causal_hierarchical_impute_stage(
    df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    diff_caps: Dict[str, float],
    cols: List[str],
    state: Dict[str, Dict[str, object]],
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, object]], pd.DataFrame]:
    out = df.copy()
    source = pd.DataFrame(index=df.index, columns=cols, dtype=object)
    for ts in out.index:
        for col in cols:
            raw_value = out.at[ts, col]
            baseline_t = _to_working_space(float(baseline_df.at[ts, col]), col)
            col_state = state[col]
            history: List[float] = col_state["history"]  # type: ignore[assignment]
            if pd.notna(raw_value):
                clipped = _clip_scalar_to_physical_bounds(float(raw_value), col)
                out.at[ts, col] = clipped
                history.append(_to_working_space(clipped, col))
                col_state["gap_run_len"] = 0
                source.at[ts, col] = "observed"
                continue

            col_state["gap_run_len"] = int(col_state["gap_run_len"]) + 1
            run_len = int(col_state["gap_run_len"])
            if not history:
                fill_t = baseline_t
                source_name = "train_seasonal_baseline_no_history"
            else:
                last_t = history[-1]
                slope = history[-1] - history[-2] if len(history) >= 2 else 0.0
                slope = float(np.clip(slope, -diff_caps[col], diff_caps[col]))
                if run_len <= SHORT_GAP_DAYS:
                    local_pred = last_t + slope
                    base_weight = SHORT_BASE_WEIGHT_SKEWED if col in GROUP_B_SKEWED_CLEANING else SHORT_BASE_WEIGHT_NORMAL
                    source_name = "short_gap_local_trend_plus_train_baseline"
                elif run_len <= LONG_GAP_DAYS:
                    progress = (run_len - SHORT_GAP_DAYS) / max(LONG_GAP_DAYS - SHORT_GAP_DAYS, 1)
                    progress = float(np.clip(progress, 0.0, 1.0))
                    local_pred = last_t + slope * (1.0 - progress)
                    base_weight = MEDIUM_BASE_WEIGHT_START + (MEDIUM_BASE_WEIGHT_END - MEDIUM_BASE_WEIGHT_START) * progress
                    source_name = "medium_gap_shrunk_trend_plus_train_baseline"
                else:
                    local_pred = baseline_t
                    base_weight = 1.0
                    source_name = "long_gap_train_seasonal_baseline"
                fill_t = (1.0 - base_weight) * local_pred + base_weight * baseline_t
            fill_raw = _clip_scalar_to_physical_bounds(_from_working_space(fill_t, col), col)
            out.at[ts, col] = fill_raw
            history.append(_to_working_space(fill_raw, col))
            source.at[ts, col] = source_name
    return out, state, source


def causal_hierarchical_impute_full(
    cleaned: pd.DataFrame,
    baseline_df: pd.DataFrame,
    diff_caps: Dict[str, float],
    cols: List[str],
    split_labels: pd.Series,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """按train→val→test顺序携带状态，禁止验证/测试信息反向进入历史。"""
    state = initialize_causal_state(cols)
    filled_parts: List[pd.DataFrame] = []
    source_parts: List[pd.DataFrame] = []
    for stage in ["train", "val", "test"]:
        stage_index = split_labels.index[split_labels.eq(stage)]
        stage_df = cleaned.loc[stage_index, cols]
        stage_baseline = baseline_df.loc[stage_index, cols]
        filled, state, sources = _causal_hierarchical_impute_stage(stage_df, stage_baseline, diff_caps, cols, state)
        filled_parts.append(filled)
        source_parts.append(sources)
    all_filled = pd.concat(filled_parts).reindex(cleaned.index)
    all_sources = pd.concat(source_parts).reindex(cleaned.index)
    if all_filled[cols].isna().any().any():
        raise ValueError(f"分层因果插补后仍有缺失：{all_filled[cols].isna().sum().to_dict()}")
    return all_filled, all_sources


def build_quality_masks(
    cleaned_before_impute: pd.DataFrame,
    aggregation_quality: pd.DataFrame,
) -> pd.DataFrame:
    quality = aggregation_quality.reindex(cleaned_before_impute.index).copy()
    for target in TARGETS:
        observed = cleaned_before_impute[target].notna()
        quality[f"{target}_observed_mask"] = observed.astype(int)
        gap_values: List[int] = []
        current = 0
        for is_observed in observed.to_numpy(dtype=bool):
            current = 0 if is_observed else current + 1
            gap_values.append(current)
        quality[f"{target}_gap_len"] = pd.Series(gap_values, index=quality.index, dtype=int)
    quality.index.name = "监测时间"
    return quality


def preprocess_raw_dataframe(
    raw: pd.DataFrame,
    mapping: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """端到端复现白洋淀阶段1逻辑；仅单位相关藻类上限保持外部数据特定配置。"""
    mapping = resolve_columns(raw) if mapping is None else mapping
    standardized, basic_report = standardize_raw(raw, mapping)
    physical, physical_report = apply_physical_qc(standardized)
    daily_raw, aggregation_quality, daily_report = aggregate_daily(physical)

    # 固定日尺度停滞规则（仅WT/DO）。
    daily_after_stagnation, stagnation_counts, stagnation_detail = apply_low_variability_sensor_rule_daily(daily_raw, TARGETS)

    # 先切分，再只用训练集拟合异常阈值。
    split, split_info = chronological_split(daily_after_stagnation.index)
    train_before_outlier = daily_after_stagnation.loc[split.eq("train"), TARGETS]
    thresholds = fit_outlier_thresholds(train_before_outlier, TARGETS)

    cleaned_parts: List[pd.DataFrame] = []
    outlier_counts_by_stage: Dict[str, Dict[str, int]] = {}
    for stage in ["train", "val", "test"]:
        stage_index = split.index[split.eq(stage)]
        cleaned_stage, counts = apply_outlier_thresholds_with_counts(
            daily_after_stagnation.loc[stage_index, TARGETS], thresholds
        )
        cleaned_parts.append(cleaned_stage)
        outlier_counts_by_stage[stage] = counts
    after_clean_before_impute = pd.concat(cleaned_parts).reindex(daily_after_stagnation.index)
    after_clean_before_impute.index.name = "监测时间"

    quality = build_quality_masks(after_clean_before_impute, aggregation_quality)
    high_value_report = make_high_value_preservation_report(
        train_reference=train_before_outlier,
        before_clean=daily_after_stagnation,
        after_clean=after_clean_before_impute,
    )

    # 只用清洗后的训练期真实值拟合插补先验和变化上限。
    train_clean = after_clean_before_impute.loc[split.eq("train"), TARGETS]
    baseline_models = fit_baseline_models(train_clean, TARGETS)
    baseline_full = make_baseline_frame(after_clean_before_impute.index, baseline_models)
    diff_caps = fit_diff_caps(train_clean, TARGETS)
    filled_targets, imputation_sources = causal_hierarchical_impute_full(
        cleaned=after_clean_before_impute,
        baseline_df=baseline_full,
        diff_caps=diff_caps,
        cols=TARGETS,
        split_labels=split,
    )

    model = filled_targets.copy()
    day_of_year = model.index.dayofyear.astype(float)
    model["dayofyear_sin"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
    model["dayofyear_cos"] = np.cos(2.0 * np.pi * day_of_year / 365.25)
    model.index.name = "监测时间"

    imputation_detail = pd.DataFrame(index=model.index)
    for target in TARGETS:
        imputation_detail[f"{target}_observed_mask"] = quality[f"{target}_observed_mask"]
        imputation_detail[f"{target}_gap_len"] = quality[f"{target}_gap_len"]
        imputation_detail[f"{target}_imputation_source"] = imputation_sources[target]
        imputation_detail[f"{target}_final_value"] = model[target]
    imputation_detail.index.name = "监测时间"

    threshold_table = pd.DataFrame([
        {"指标": target, "下限": bounds[0], "上限": bounds[1], "拟合数据": "独立水库训练集"}
        for target, bounds in thresholds.items()
    ])
    cleaning_rows: List[Dict[str, Any]] = []
    for target in TARGETS:
        cleaning_rows.append({
            "指标": target,
            "4h物理范围剔除数": int(physical_report.get(f"{target}_物理范围无效数", 0)),
            "日尺度低变幅停滞剔除日数": int(stagnation_counts.get(target, 0)),
            "训练集异常阈值剔除日数": int(outlier_counts_by_stage["train"].get(target, 0)),
            "验证集异常阈值剔除日数": int(outlier_counts_by_stage["val"].get(target, 0)),
            "测试集异常阈值剔除日数": int(outlier_counts_by_stage["test"].get(target, 0)),
        })
    cleaning_report = pd.DataFrame(cleaning_rows)

    return {
        "column_mapping": mapping,
        "clean_4h": physical,
        "daily_before_model_clean": daily_raw,
        "daily_after_stagnation": daily_after_stagnation,
        "observed_daily": after_clean_before_impute,
        "quality_daily": quality,
        "model_daily": model,
        "imputation_detail": imputation_detail,
        "split": split,
        "stagnation_segments": stagnation_detail,
        "outlier_thresholds": threshold_table,
        "cleaning_report": cleaning_report,
        "high_value_preservation": high_value_report,
        "baseline_frame": baseline_full,
        "reports": {
            "基础清洗": basic_report,
            "物理范围": physical_report,
            "日聚合": daily_report,
            "日尺度低变幅停滞": stagnation_counts,
            "时间切分": split_info,
            "异常阈值": {target: {"下限": b[0], "上限": b[1], "拟合数据": "train_only"} for target, b in thresholds.items()},
            "单步变化上限": diff_caps,
            "说明": "4h尺度不删除停滞；仅WT/DO执行白洋淀同口径日尺度停滞检测。",
        },
    }


# =============================================================================
# 4. 训练期统计诊断
# =============================================================================

def natural_day_acf(series: pd.Series, lag: int) -> float:
    clean = pd.to_numeric(series, errors="coerce")
    paired = pd.concat([clean, clean.shift(lag)], axis=1).dropna()
    if len(paired) < max(20, lag // 3):
        return np.nan
    return float(paired.iloc[:, 0].corr(paired.iloc[:, 1]))


def safe_ratio(numerator: float, denominator: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator == 0:
        return np.nan
    return float(numerator / denominator)


def longest_missing_run(mask: pd.Series) -> int:
    longest = current = 0
    for value in mask.fillna(0).astype(int):
        current = 0 if value == 1 else current + 1
        longest = max(longest, current)
    return longest


def compute_training_statistics(
    observed: pd.DataFrame,
    quality: pd.DataFrame,
    split: pd.Series,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    train = split.eq("train")
    for target in TARGETS:
        values = pd.to_numeric(observed.loc[train, target], errors="coerce").dropna()
        mask = quality.loc[train, f"{target}_observed_mask"]
        if values.empty:
            continue
        p50 = float(values.quantile(0.50))
        rows.append({
            "站点": EXTERNAL_SITE_NAME,
            "指标": target,
            "单位": ALGAE_UNITS[target] if target in ALGAE_TARGETS else {
                "水温": "℃", "溶解氧": "mg/L", "总磷": "mg/L"
            }[target],
            "统计口径": "训练期真实观测日",
            "训练自然日数": int(train.sum()),
            "真实观测日数": len(values),
            "缺失率": float(1.0 - mask.mean()),
            "最长连续缺失日数": longest_missing_run(mask),
            "均值": float(values.mean()),
            "中位数": p50,
            "标准差": float(values.std(ddof=1)),
            "IQR": float(values.quantile(0.75) - values.quantile(0.25)),
            "偏度": float(values.skew()),
            "峰度": float(values.kurt()),
            "CV": safe_ratio(float(values.std(ddof=1)), float(values.mean())),
            "P95_P50": safe_ratio(float(values.quantile(0.95)), p50),
            "最大值_中位数": safe_ratio(float(values.max()), p50),
            "ACF_lag1": natural_day_acf(observed.loc[train, target], 1),
            "ACF_lag7": natural_day_acf(observed.loc[train, target], 7),
            "ACF_lag30": natural_day_acf(observed.loc[train, target], 30),
            "ACF_lag365": natural_day_acf(observed.loc[train, target], 365),
        })
    return pd.DataFrame(rows)


# =============================================================================
# 5. 规则读取、建模数据构造与评价
# =============================================================================

def load_consensus_rules() -> Tuple[Dict[str, str], str, Dict[str, Any]]:
    if E2_RULE_JSON.exists():
        with E2_RULE_JSON.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if not bool(payload.get("locked")):
            raise ValueError("E2规则文件未标记locked=true。")
        if bool(payload.get("test_data_used_for_rule_selection")):
            raise ValueError("E2规则文件显示测试数据参与选规则，不能用于无泄漏外部验证。")
        consensus = payload.get("consensus_rules")
        if not isinstance(consensus, dict):
            raise ValueError("E2规则文件缺少consensus_rules。")
        required = {"水温", "溶解氧", "总磷", "藻密度"}
        if not required.issubset(consensus):
            raise ValueError(f"E2共识规则缺少指标：{sorted(required - set(consensus))}")
        return {k: str(consensus[k]) for k in required}, str(E2_RULE_JSON), payload

    if not ALLOW_FALLBACK_CONSENSUS:
        raise FileNotFoundError(
            f"缺少E2规则文件：{E2_RULE_JSON}。请复制真实E2_锁定规则.json或修改路径。"
        )
    payload = {
        "locked": True,
        "selection_data": "fallback_from_current_manuscript_results",
        "test_data_used_for_rule_selection": False,
        "consensus_rules": FALLBACK_CONSENSUS_RULES,
    }
    print(
        "⚠️ 未找到E2规则JSON，使用当前论文结果中的回退共识："
        f"{FALLBACK_CONSENSUS_RULES}。正式投稿前请改为读取真实JSON。"
    )
    return FALLBACK_CONSENSUS_RULES.copy(), "代码内回退共识", payload


def make_scaler(name: str):
    if name == "minmax":
        return MinMaxScaler()
    if name == "standard":
        return StandardScaler()
    if name == "robust":
        return RobustScaler()
    raise ValueError(f"未知Scaler：{name}")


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


def build_dataset(
    model_daily: pd.DataFrame,
    observed_daily: pd.DataFrame,
    quality_daily: pd.DataFrame,
    split: pd.Series,
    spec: ExperimentSpec,
) -> Dict[str, Any]:
    target = spec.external_target
    raw_unclipped = pd.to_numeric(model_daily[target], errors="coerce")
    raw = pd.Series(
        clip_predictions_to_physical_bounds(raw_unclipped.to_numpy(dtype=float), target),
        index=model_daily.index,
        name=target,
    )
    if raw.isna().any():
        raise ValueError(f"{target}的日尺度建模序列仍含缺失值。")

    train_mask = split.eq("train")
    if raw.loc[train_mask].notna().sum() < 30:
        raise ValueError(f"{target}训练期有效建模值不足30天。")

    factor = LOG_SCALE_FACTOR[target] if spec.use_log1p else 1.0
    transformed_level = (
        np.log1p(raw.clip(lower=0) * factor)
        if spec.use_log1p else raw.copy()
    )
    features = pd.DataFrame({
        "level": transformed_level,
        "diff1": transformed_level.diff().fillna(0.0),
    }, index=model_daily.index)
    if spec.use_time_features:
        features[["dayofyear_sin", "dayofyear_cos"]] = model_daily[
            ["dayofyear_sin", "dayofyear_cos"]
        ]

    target_diff = transformed_level.diff(spec.horizon)

    feature_scaler = make_scaler(spec.scaler)
    feature_scaler.fit(features.loc[train_mask])
    x_all = feature_scaler.transform(features)

    y_train = target_diff.loc[train_mask].dropna().to_numpy().reshape(-1, 1)
    if len(y_train) < 20:
        raise ValueError(f"{target}训练期目标差分不足20个。")
    y_scaler = make_scaler(spec.scaler)
    y_scaler.fit(y_train)
    y_all = np.full(len(model_daily), np.nan, dtype=float)
    valid_y = target_diff.notna()
    y_all[valid_y.to_numpy()] = y_scaler.transform(
        target_diff.loc[valid_y].to_numpy().reshape(-1, 1)
    ).ravel()

    quality = pd.DataFrame({
        "observed": quality_daily[f"{target}_observed_mask"].astype(bool),
        "gap_len": quality_daily[f"{target}_gap_len"].astype(float),
    }, index=model_daily.index)
    weights = sample_weights_from_quality(quality)

    stages: Dict[str, Dict[str, list]] = {
        stage: {
            "X": [], "y": [], "date": [], "input_last_date": [],
            "base_z": [], "true": [], "weight": [], "gap_len": [],
        }
        for stage in ["train", "val", "test"]
    }

    n = len(model_daily)
    max_start = n - LOOKBACK_DAYS - spec.horizon + 1
    for start_pos in range(max(0, max_start)):
        input_end = start_pos + LOOKBACK_DAYS - 1
        target_pos = input_end + spec.horizon
        stage = split.iloc[target_pos]
        if stage not in stages or not np.isfinite(y_all[target_pos]):
            continue

        input_observed = quality["observed"].iloc[start_pos:input_end + 1].to_numpy(dtype=bool)
        completeness = float(input_observed.mean())
        max_gap = _window_max_gap(input_observed)
        if completeness < MIN_INPUT_COMPLETENESS or max_gap > MAX_INPUT_GAP_DAYS:
            continue

        target_observed = bool(quality["observed"].iloc[target_pos])
        if stage in {"val", "test"} and not target_observed:
            continue
        weight = float(weights.iloc[target_pos])
        if stage == "train" and weight <= 0:
            continue

        stages[stage]["X"].append(x_all[start_pos:input_end + 1])
        stages[stage]["y"].append(y_all[target_pos])
        stages[stage]["date"].append(model_daily.index[target_pos])
        stages[stage]["input_last_date"].append(model_daily.index[input_end])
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

    train_observed = pd.to_numeric(
        observed_daily.loc[train_mask, target], errors="coerce"
    ).dropna().to_numpy()

    return {
        "spec": spec,
        "raw": raw,
        "stages": stages,
        "y_scaler": y_scaler,
        "log_factor": factor,
        "train_observed": train_observed,
        "feature_names": features.columns.tolist(),
        "target_definition": "future_transformed_level_difference",
        "inverse_reconstruction": "base_transformed_level_plus_predicted_difference",
    }


def build_lstm_model(input_shape: Tuple[int, int]):
    if not HAS_TENSORFLOW:
        raise ImportError(
            "未安装TensorFlow。请在PyCharm Terminal运行：pip install tensorflow"
        )
    model = Sequential([
        LSTM(LSTM_UNITS_1, return_sequences=True, input_shape=input_shape),
        Dropout(DROPOUT),
        LSTM(LSTM_UNITS_2),
        Dropout(DROPOUT),
        Dense(1),
    ])
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="mse",
    )
    return model


def inverse_prediction(
    pred_scaled: np.ndarray,
    base_z: np.ndarray,
    spec: ExperimentSpec,
    y_scaler,
    factor: float,
) -> np.ndarray:
    pred_diff = y_scaler.inverse_transform(
        np.asarray(pred_scaled).reshape(-1, 1)
    ).ravel()
    pred_level = np.asarray(base_z, dtype=float) + pred_diff
    if spec.use_log1p:
        return np.expm1(pred_level) / factor
    return pred_level


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray, threshold: Optional[float]) -> float:
    if threshold is None:
        return np.nan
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
        return {
            "RMSE": np.nan, "MAE": np.nan, "R2": np.nan, "MAPE": np.nan,
            "nRMSE_IQR": np.nan, "MASE": np.nan,
        }

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else np.nan
    iqr = float(np.subtract(*np.percentile(y_true, [75, 25])))
    nrmse_iqr = rmse / iqr if iqr > 0 else np.nan
    mase = np.nan
    if train_observed is not None:
        train_clean = np.asarray(train_observed, dtype=float)
        train_clean = train_clean[np.isfinite(train_clean)]
        if len(train_clean) > 1:
            denominator = float(np.mean(np.abs(np.diff(train_clean))))
            mase = mae / denominator if denominator > 0 else np.nan

    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "MAPE": safe_mape(y_true, y_pred, MAPE_THRESHOLDS[target]),
        "nRMSE_IQR": nrmse_iqr,
        "MASE": mase,
    }


def run_one_experiment(
    model_daily: pd.DataFrame,
    observed_daily: pd.DataFrame,
    quality_daily: pd.DataFrame,
    split: pd.Series,
    spec: ExperimentSpec,
    seed: int,
    role: str,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    set_seed(seed)
    data = build_dataset(
        model_daily=model_daily,
        observed_daily=observed_daily,
        quality_daily=quality_daily,
        split=split,
        spec=spec,
    )
    train = data["stages"]["train"]
    val = data["stages"]["val"]
    test = data["stages"]["test"]
    if len(train["X"]) < 30 or len(val["X"]) < 5 or len(test["X"]) < 5:
        raise ValueError(
            f"{spec.external_target}-{spec.exp_id}样本不足："
            f"train={len(train['X'])}, val={len(val['X'])}, test={len(test['X'])}"
        )

    model = build_lstm_model((train["X"].shape[1], train["X"].shape[2]))
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=DEFAULT_PATIENCE,
            restore_best_weights=True,
            mode="min",
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=REDUCE_LR_PATIENCE,
            min_lr=1e-6,
            mode="min",
        ),
    ]

    start = time.perf_counter()
    history = model.fit(
        train["X"],
        train["y"],
        sample_weight=train["weight"],
        validation_data=(val["X"], val["y"]),
        epochs=DEFAULT_EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=False,
        verbose=VERBOSE_FIT,
        callbacks=callbacks,
    )
    pred_scaled = model.predict(test["X"], verbose=0).ravel()
    elapsed = time.perf_counter() - start
    pred_unclipped = inverse_prediction(
        pred_scaled=pred_scaled,
        base_z=test["base_z"],
        spec=spec,
        y_scaler=data["y_scaler"],
        factor=data["log_factor"],
    )
    pred_original = clip_predictions_to_physical_bounds(pred_unclipped, spec.external_target)
    clipping_count = int(np.sum(~np.isclose(pred_original, pred_unclipped, equal_nan=True)))
    metrics = regression_metrics(
        y_true=test["true"],
        y_pred=pred_original,
        target=spec.external_target,
        train_observed=data["train_observed"],
    )
    unclipped_metrics = regression_metrics(
        y_true=test["true"],
        y_pred=pred_unclipped,
        target=spec.external_target,
        train_observed=data["train_observed"],
    )

    result = {
        "站点": EXTERNAL_SITE_NAME,
        "指标": spec.external_target,
        "规则映射来源指标": spec.source_target,
        "方案类别": role,
        "实验编号": spec.exp_id,
        "方法": spec.method,
        "缩放方式": spec.scaler,
        "是否log1p": spec.use_log1p,
        "是否周期特征": spec.use_time_features,
        "输入特征": "、".join(data["feature_names"]),
        "模型": "LSTM",
        "预测步长/d": spec.horizon,
        "随机种子": seed,
        "训练样本数": len(train["X"]),
        "验证样本数": len(val["X"]),
        "测试样本数": len(test["X"]),
        "训练预测总耗时/s": elapsed,
        "参数量": int(model.count_params()),
        "训练轮数": len(history.history.get("loss", [])),
        "预测值物理范围裁剪数": clipping_count,
        "预测裁剪下限": PHYSICAL_BOUNDS[spec.external_target][0],
        "预测裁剪上限": PHYSICAL_BOUNDS[spec.external_target][1],
        **{f"Test_{k}": v for k, v in metrics.items()},
        **{f"Unclipped_Test_{k}": v for k, v in unclipped_metrics.items()},
    }

    prediction = pd.DataFrame({
        "站点": EXTERNAL_SITE_NAME,
        "指标": spec.external_target,
        "规则映射来源指标": spec.source_target,
        "方案类别": role,
        "实验编号": spec.exp_id,
        "随机种子": seed,
        "目标日期": pd.to_datetime(test["date"]),
        "输入窗口末日": pd.to_datetime(test["input_last_date"]),
        "真实值": test["true"],
        "预测值_裁剪前": pred_unclipped,
        "预测值": pred_original,
        "是否发生物理裁剪": (~np.isclose(pred_original, pred_unclipped, equal_nan=True)).astype(int),
        "误差": pred_original - test["true"],
        "绝对误差": np.abs(pred_original - test["true"]),
    })

    clear_session()
    return result, prediction


# =============================================================================
# 6. 结果汇总
# =============================================================================

def relative_improvement(base: float, proposed: float) -> float:
    if not np.isfinite(base) or not np.isfinite(proposed) or base == 0:
        return np.nan
    return float((base - proposed) / base * 100.0)


def build_seed_improvements(results: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for (target, seed), group in results.groupby(["指标", "随机种子"]):
        baseline = group[group["方案类别"].eq("Baseline")]
        locked = group[group["方案类别"].eq("LockedRule")]
        if baseline.empty or locked.empty:
            continue
        b = baseline.iloc[0]
        p = locked.iloc[0]
        rows.append({
            "站点": EXTERNAL_SITE_NAME,
            "指标": target,
            "随机种子": seed,
            "Baseline实验编号": b["实验编号"],
            "LockedRule实验编号": p["实验编号"],
            "RMSE改善率/%": relative_improvement(b["Test_RMSE"], p["Test_RMSE"]),
            "MAE改善率/%": relative_improvement(b["Test_MAE"], p["Test_MAE"]),
            "MAPE改善率/%": relative_improvement(b["Test_MAPE"], p["Test_MAPE"]),
            "nRMSE_IQR改善率/%": relative_improvement(
                b["Test_nRMSE_IQR"], p["Test_nRMSE_IQR"]
            ),
            "MASE改善率/%": relative_improvement(b["Test_MASE"], p["Test_MASE"]),
            "R2变化": float(p["Test_R2"] - b["Test_R2"]),
        })
    return pd.DataFrame(rows)


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "Test_RMSE", "Test_MAE", "Test_R2",
        "Test_MAPE", "Test_nRMSE_IQR", "Test_MASE",
        "训练预测总耗时/s", "训练轮数",
    ]
    summary = results.groupby(
        ["站点", "指标", "规则映射来源指标", "方案类别",
         "实验编号", "方法", "缩放方式", "是否log1p", "是否周期特征"],
        dropna=False,
    )[metric_cols].agg(["mean", "std", "median", "min", "max"])
    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    return summary.reset_index()


def summarize_improvements(improvements: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for target, group in improvements.groupby("指标"):
        row: Dict[str, Any] = {
            "站点": EXTERNAL_SITE_NAME,
            "指标": target,
            "随机种子数": int(group["随机种子"].nunique()),
            "RMSE正改善种子数": int((group["RMSE改善率/%"] > 0).sum()),
            "MAE正改善种子数": int((group["MAE改善率/%"] > 0).sum()),
        }
        for metric in [
            "RMSE改善率/%", "MAE改善率/%", "MAPE改善率/%",
            "nRMSE_IQR改善率/%", "MASE改善率/%", "R2变化",
        ]:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_均值"] = float(values.mean())
            row[f"{metric}_标准差"] = float(values.std(ddof=1))
            row[f"{metric}_中位数"] = float(values.median())
            row[f"{metric}_最小值"] = float(values.min())
            row[f"{metric}_最大值"] = float(values.max())
        rows.append(row)
    return pd.DataFrame(rows)


def build_mean_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    return predictions.groupby(
        ["站点", "指标", "方案类别", "实验编号", "目标日期"],
        as_index=False,
    ).agg(
        真实值=("真实值", "first"),
        预测均值=("预测值", "mean"),
        预测标准差=("预测值", "std"),
        随机种子数=("随机种子", "nunique"),
    )






def save_excel(path: Path, sheets: Dict[str, pd.DataFrame]) -> None:
    ensure_dir(path.parent)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, frame in sheets.items():
            pd.DataFrame(frame).to_excel(
                writer, sheet_name=str(sheet_name)[:31], index=False
            )


# =============================================================================
# 7. 正式实验
# =============================================================================

def run_e12() -> None:
    validate_settings()
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"原始文件不存在：{RAW_FILE}")
    if not HAS_TENSORFLOW:
        raise ImportError(
            "正式E12需要TensorFlow。请安装：pip install tensorflow"
        )

    output_dir = ensure_dir(OUTPUT_ROOT)
    print("=" * 90)
    print("E12 独立水库跨区域外部验证（与白洋淀流程严格对齐）")
    print(f"原始文件：{RAW_FILE}")
    print(f"输出目录：{output_dir}")
    print("=" * 90)

    raw = read_table(RAW_FILE)
    raw.columns = raw.columns.astype(str).str.strip()
    print(f"原始列名：{raw.columns.tolist()}")

    processed = preprocess_raw_dataframe(raw)
    mapping = processed["column_mapping"]
    print(f"识别列映射：{mapping}")

    model_daily = processed["model_daily"]
    observed_daily = processed["observed_daily"]
    quality_daily = processed["quality_daily"]
    split = processed["split"]

    # 保存预处理与质量控制文件。
    processed["clean_4h"].to_csv(
        output_dir / "E12_4h质量控制后数据.csv", index=False, encoding="utf-8-sig"
    )
    observed_daily.reset_index().to_csv(
        output_dir / "E12_daily_observed_wide.csv", index=False, encoding="utf-8-sig"
    )
    quality_daily.reset_index().to_csv(
        output_dir / "E12_daily_observed_gap_mask.csv", index=False, encoding="utf-8-sig"
    )
    model_daily.reset_index().to_csv(
        output_dir / "E12_all_clean_daily_wide.csv", index=False, encoding="utf-8-sig"
    )
    split.rename("split").reset_index().to_csv(
        output_dir / "E12_daily_split_labels.csv", index=False, encoding="utf-8-sig"
    )
    processed["imputation_detail"].reset_index().to_csv(
        output_dir / "E12_imputation_detail.csv", index=False, encoding="utf-8-sig"
    )
    processed["daily_before_model_clean"].reset_index().to_csv(
        output_dir / "E12_daily_before_model_clean.csv", index=False, encoding="utf-8-sig"
    )
    processed["daily_after_stagnation"].reset_index().to_csv(
        output_dir / "E12_daily_after_WT_DO_stagnation_clean.csv", index=False, encoding="utf-8-sig"
    )
    processed["stagnation_segments"].to_csv(
        output_dir / "E12_WT_DO日尺度低变幅停滞片段.csv", index=False, encoding="utf-8-sig"
    )
    processed["outlier_thresholds"].to_csv(
        output_dir / "E12_训练集拟合异常阈值.csv", index=False, encoding="utf-8-sig"
    )
    processed["cleaning_report"].to_csv(
        output_dir / "E12_清洗剔除统计.csv", index=False, encoding="utf-8-sig"
    )
    processed["high_value_preservation"].to_csv(
        output_dir / "E12_高值保留诊断.csv", index=False, encoding="utf-8-sig"
    )
    save_json(output_dir / "E12_字段映射.json", mapping)
    save_json(output_dir / "E12_质量控制报告.json", processed["reports"])

    stats = compute_training_statistics(observed_daily, quality_daily, split)
    stats = stats.loc[stats["指标"].isin(REPORTED_TARGETS)].copy()
    stats.to_csv(output_dir / "E12_训练期统计特征.csv", index=False, encoding="utf-8-sig")

    consensus, rule_source, rule_payload = load_consensus_rules()
    save_json(output_dir / "E12_采用的白洋淀共识规则.json", {
        "规则文件来源": rule_source,
        "白洋淀共识规则": consensus,
        "外部指标映射": RULE_TARGET_MAP,
        "原始E2载荷": rule_payload,
    })

    # 构建每个外部指标的 baseline 与锁定规则。
    comparison_specs: Dict[str, Dict[str, ExperimentSpec]] = {}
    for target in REPORTED_TARGETS:
        source_target = RULE_TARGET_MAP[target]
        baseline = external_spec(BASELINE_IDS[target], target)
        locked_id = consensus[source_target]
        locked = external_spec(locked_id, target)
        comparison_specs[target] = {"Baseline": baseline, "LockedRule": locked}
        print(
            f"{target}: Baseline={baseline.exp_id}({baseline.method}) | "
            f"LockedRule={locked.exp_id}({locked.method})"
        )

    result_rows: List[Dict[str, Any]] = []
    prediction_frames: List[pd.DataFrame] = []

    for target in REPORTED_TARGETS:
        baseline_cache: Dict[int, Tuple[Dict[str, Any], pd.DataFrame]] = {}
        for seed in MULTI_SEEDS:
            for role in ["Baseline", "LockedRule"]:
                spec = comparison_specs[target][role]
                print(f"[E12] {target} | {role} | {spec.exp_id} | seed={seed}")

                # 锁定规则等于基准时复用相同种子结果，避免重复训练且保证0改善精确成立。
                if (
                    role == "LockedRule"
                    and spec.exp_id == comparison_specs[target]["Baseline"].exp_id
                ):
                    base_result, base_pred = baseline_cache[seed]
                    result = dict(base_result)
                    result.update({
                        "方案类别": "LockedRule",
                        "实验编号": spec.exp_id,
                        "方法": spec.method,
                        "缩放方式": spec.scaler,
                        "是否log1p": spec.use_log1p,
                        "是否周期特征": spec.use_time_features,
                        "结果复用说明": "锁定规则与Baseline相同，复用同种子训练结果",
                    })
                    prediction = base_pred.copy()
                    prediction["方案类别"] = "LockedRule"
                    prediction["实验编号"] = spec.exp_id
                else:
                    result, prediction = run_one_experiment(
                        model_daily=model_daily,
                        observed_daily=observed_daily,
                        quality_daily=quality_daily,
                        split=split,
                        spec=spec,
                        seed=seed,
                        role=role,
                    )
                    result["结果复用说明"] = ""
                    if role == "Baseline":
                        baseline_cache[seed] = (dict(result), prediction.copy())

                result["规则文件来源"] = rule_source
                result_rows.append(result)
                prediction_frames.append(prediction)

    results = pd.DataFrame(result_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    improvements = build_seed_improvements(results)
    result_summary = summarize_results(results)
    improvement_summary = summarize_improvements(improvements)
    mean_predictions = build_mean_predictions(predictions)

    results.to_csv(output_dir / "E12_逐种子结果.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(output_dir / "E12_预测明细.csv", index=False, encoding="utf-8-sig")
    improvements.to_csv(output_dir / "E12_逐种子改善率.csv", index=False, encoding="utf-8-sig")
    result_summary.to_csv(output_dir / "E12_跨种子结果汇总.csv", index=False, encoding="utf-8-sig")
    improvement_summary.to_csv(
        output_dir / "E12_跨种子改善率汇总.csv", index=False, encoding="utf-8-sig"
    )
    mean_predictions.to_csv(
        output_dir / "E12_种子均值预测.csv", index=False, encoding="utf-8-sig"
    )

    config_record = {
        "RAW_FILE": RAW_FILE,
        "EXCEL_SHEET_NAME": EXCEL_SHEET_NAME,
        "OUTPUT_ROOT": OUTPUT_ROOT,
        "EXTERNAL_SITE_NAME": EXTERNAL_SITE_NAME,
        "COLUMN_MAPPING": mapping,
        "ALGAE_UNITS": ALGAE_UNITS,
        "ALGAE_PHYSICAL_MAX": ALGAE_PHYSICAL_MAX,
        "ALGAE_MAPE_THRESHOLDS": ALGAE_MAPE_THRESHOLDS,
        "TRAIN_RATIO": TRAIN_RATIO,
        "预处理严格对齐说明": {
            "4h停滞删除": False,
            "日尺度停滞检测指标": GROUP_A_SENSOR,
            "日尺度停滞窗口_d": DEAD_SENSOR_WINDOW_DAYS,
            "日尺度停滞范围阈值": DEAD_SENSOR_RANGE_EPS_MAP,
            "异常阈值拟合": "train_only",
            "插补": "white-paper-stage1-hierarchical-causal",
            "预测值物理裁剪": True,
        },
        "VAL_RATIO": VAL_RATIO,
        "TEST_RATIO": TEST_RATIO,
        "LOOKBACK_DAYS": LOOKBACK_DAYS,
        "FORECAST_HORIZON": FORECAST_HORIZON,
        "MULTI_SEEDS": MULTI_SEEDS,
        "LSTM": {
            "epochs": DEFAULT_EPOCHS,
            "patience": DEFAULT_PATIENCE,
            "reduce_lr_patience": REDUCE_LR_PATIENCE,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "dropout": DROPOUT,
            "units_1": LSTM_UNITS_1,
            "units_2": LSTM_UNITS_2,
            "loss": "mse",
            "shuffle": False,
        },
        "规则来源": rule_source,
        "共识规则": consensus,
    }
    save_json(output_dir / "E12_实验配置.json", config_record)

    save_excel(output_dir / "E12_独立水库跨区域验证.xlsx", {
        "训练期统计特征": stats,
        "逐种子结果": results,
        "跨种子结果汇总": result_summary,
        "逐种子改善率": improvements,
        "改善率汇总": improvement_summary,
        "种子均值预测": mean_predictions,
        "时间切分": pd.DataFrame([processed["reports"]["时间切分"]]),
        "异常阈值": processed["outlier_thresholds"],
        "清洗剔除统计": processed["cleaning_report"],
        "高值保留诊断": processed["high_value_preservation"],
        "日尺度停滞片段": processed["stagnation_segments"],
        "列映射": pd.DataFrame([
            {"逻辑字段": k, "原始列名": v} for k, v in mapping.items()
        ]),
    })


    print("\nE12运行结束。核心输出：")
    print(output_dir / "E12_独立水库跨区域验证.xlsx")
    print(improvement_summary.to_string(index=False))


# =============================================================================
# 8. 运行入口
# =============================================================================





def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="E12独立水库跨区域外部验证（严格对齐版）")
    parser.add_argument("--raw-file", type=str, default=None, help="覆盖原始Excel/CSV路径。")
    parser.add_argument("--output-dir", type=str, default=None, help="覆盖输出目录。")
    parser.add_argument("--rule-json", type=str, default=None, help="覆盖E2_锁定规则.json路径。")
    parser.add_argument("--sheet", type=str, default=None, help="覆盖Excel工作表名。")
    return parser.parse_args()


def apply_cli_overrides(args: argparse.Namespace) -> None:
    global RAW_FILE, OUTPUT_ROOT, E2_RULE_JSON, EXCEL_SHEET_NAME
    if args.raw_file:
        RAW_FILE = Path(args.raw_file)
    if args.output_dir:
        OUTPUT_ROOT = Path(args.output_dir)
    if args.rule_json:
        E2_RULE_JSON = Path(args.rule_json)
    if args.sheet:
        EXCEL_SHEET_NAME = args.sheet


if __name__ == "__main__":
    args = parse_args()
    apply_cli_overrides(args)
    run_e12()
