"""Portable paths; environment variables may override the package-local defaults."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def configured(name, default):
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else Path(default).resolve()

RAW_BAI = configured("WQ_RAW_BAI", ROOT / "data/baiyangdian.xlsx")
RAW_CHANGTAN = configured("WQ_RAW_CHANGTAN", ROOT / "data/changtan.xlsx")
PROCESSED_DIR = configured("WQ_PROCESSED_DIR", ROOT / "data/processed_baiyangdian")
RESULTS_DIR = configured("WQ_RESULTS_DIR", ROOT / "results")
LOCKED_RULES = configured("WQ_RULE_JSON", RESULTS_DIR / "E2_留一站点规则验证/E2_锁定规则.json")
E12_DIR = RESULTS_DIR / "E12_cross_waterbody"
