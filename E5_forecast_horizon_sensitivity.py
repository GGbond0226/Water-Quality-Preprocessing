# -*- coding: utf-8 -*-
"""E5：多预测步长敏感性"""

from ei_common import *

# 9. E5：多预测步长
# ==============================================================================

def experiment_e5_multi_horizon() -> Tuple[pd.DataFrame, pd.DataFrame]:
    output_dir = ensure_dir(OUTPUT_ROOT / "E5_多预测步长")
    rules = load_locked_rules_file()["rules_by_external_station"]
    rows: List[Dict[str, Any]] = []
    for horizon in FORECAST_HORIZONS:
        for station in RUN_STATIONS:
            for target in RUN_TARGETS:
                locked_id = rules[station][target]
                for role, exp_id in [("Baseline", BASELINE_IDS[target]), ("LockedRule", locked_id)]:
                    print(f"[E5] h={horizon} | {station} | {target} | {role}")
                    result, _ = run_experiment(
                        station=station,
                        spec=spec_by_id(exp_id, horizon=horizon),
                        seed=RULE_DEVELOPMENT_SEED,
                        model_type=MAIN_MODEL,
                        evaluation_stage="test",
                    )
                    result["方案类别"] = role
                    rows.append(result)
    results = pd.DataFrame(rows)
    summary = results.groupby(
        ["指标", "方案类别", "预测步长/d"], as_index=False
    ).agg(
        站点数=("站点", "nunique"),
        Test_RMSE均值=("Test_RMSE", "mean"),
        Test_MAE均值=("Test_MAE", "mean"),
        Test_R2均值=("Test_R2", "mean"),
    )
    results.to_csv(output_dir / "E5_多预测步长单次结果.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "E5_多预测步长汇总.csv", index=False, encoding="utf-8-sig")
    save_excel(output_dir / "E5_多预测步长.xlsx", {"单次结果": results, "汇总": summary})
    return results, summary


# ==============================================================================


def main() -> None:
    validate_basic_configuration(require_tensorflow=True)
    print("开始运行E5：多预测步长敏感性")
    experiment_e5_multi_horizon()
    print("E5运行完成。")


if __name__ == "__main__":
    main()
