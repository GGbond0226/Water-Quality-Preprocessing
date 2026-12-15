# -*- coding: utf-8 -*-
"""E6：多模型泛化验证"""

from ei_common import *

# 10. E6：多模型泛化
# ==============================================================================

def experiment_e6_multi_model() -> Tuple[pd.DataFrame, pd.DataFrame]:
    output_dir = ensure_dir(OUTPUT_ROOT / "E6_多模型验证")
    rules = load_locked_rules_file()["rules_by_external_station"]
    rows: List[Dict[str, Any]] = []
    for station in RUN_STATIONS:
        for target in RUN_TARGETS:
            locked_id = rules[station][target]
            for model_type in ("HGBR", "GRU", "LSTM"):
                comparisons = [("Baseline", BASELINE_IDS[target]), ("LockedRule", locked_id)]
                for role, exp_id in comparisons:
                    print(f"[E6] {station} | {target} | {model_type} | {role}")
                    result, _ = run_experiment(
                        station=station,
                        spec=spec_by_id(exp_id),
                        seed=RULE_DEVELOPMENT_SEED,
                        model_type=model_type,
                        evaluation_stage="test",
                    )
                    result["方案类别"] = role
                    rows.append(result)
    results = pd.DataFrame(rows)
    summary = pd.DataFrame()
    if not results.empty:
        summary = results.groupby(
            ["指标", "模型", "方案类别"], as_index=False
        ).agg(
            站点数=("站点", "nunique"),
            Test_RMSE均值=("Test_RMSE", "mean"),
            Test_MAE均值=("Test_MAE", "mean"),
            Test_R2均值=("Test_R2", "mean"),
        )
    results.to_csv(output_dir / "E6_多模型单次结果.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "E6_多模型汇总.csv", index=False, encoding="utf-8-sig")
    save_excel(output_dir / "E6_多模型验证.xlsx", {"单次结果": results, "汇总": summary})
    return results, summary


def main() -> None:
    validate_basic_configuration(require_tensorflow=True)
    print("开始运行E6：多模型泛化验证")
    experiment_e6_multi_model()
    print("E6运行完成。")


if __name__ == "__main__":
    main()
