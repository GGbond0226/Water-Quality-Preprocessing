"""Run the manuscript experiments in dependency order."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = {
    "PRE": "data_pre.py",
    "E0": "E0_data_characterization.py",
    "E1": "E1_candidate_validation.py",
    "E2": "E2_loso_selection_and_test.py",
    "E4": "E4_random_seed_sensitivity.py",
    "E5": "E5_forecast_horizon_sensitivity.py",
    "E6": "E6_model_sensitivity.py",
    "E7": "E7_rolling_origin_evaluation.py",
    "E10": "E10_moving_block_bootstrap.py",
    "E11": "E11_training_target_sensitivity.py",
    "E12": "E12_cross_waterbody_evaluation.py",
    "E12B": "E12_block_bootstrap.py",
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=[*STAGES, "paper"])
    parser.add_argument("--raw-bai", type=Path)
    parser.add_argument("--raw-changtan", type=Path)
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    args = parser.parse_args()
    env = os.environ.copy()
    for var, value in (("WQ_RAW_BAI", args.raw_bai), ("WQ_RAW_CHANGTAN", args.raw_changtan),
                       ("WQ_PROCESSED_DIR", args.processed_dir), ("WQ_RESULTS_DIR", args.results_dir)):
        if value is not None:
            env[var] = str(value.expanduser().resolve())
    env.setdefault("PYTHONIOENCODING", "utf-8")
    stages = [s for a in args.stages for s in (STAGES if a == "paper" else (a,))]
    for stage in stages:
        print(f"\n>>> {stage}: {STAGES[stage]}", flush=True)
        subprocess.run([sys.executable, str(ROOT / STAGES[stage])], cwd=ROOT, env=env, check=True)

if __name__ == "__main__":
    main()
