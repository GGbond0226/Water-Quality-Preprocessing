# -*- coding: utf-8 -*-
"""E2：留一站点规则锁定与外部测试"""

from ei_common import *

# 6. E2：留一站点规则锁定与外部测试
# ==============================================================================

def build_locked_rules(validation_results: pd.DataFrame) -> Dict[str, Any]:
    valid = validation_results[
        validation_results.get("Val_RMSE", pd.Series(index=validation_results.index, dtype=float)).notna()
    ].copy()
    fold_rows: List[Dict[str, Any]] = []
    rules_by_external_station: Dict[str, Dict[str, str]] = {}

    for fold in build_loso_folds(RUN_STATIONS):
        external = str(fold["external_station"])
        development = list(fold["development_stations"])
        development_results = valid[valid["站点"].isin(development)].copy()
        target_rules: Dict[str, str] = {}
        for target in RUN_TARGETS:
            selected = select_locked_rule(
                validation_results=development_results,
                target=target,
                baseline_id=BASELINE_IDS[target],
                min_consistency=MIN_DIRECTION_CONSISTENCY,
            )
            target_rules[target] = str(selected["实验编号"])
            fold_rows.append({
                "外部站点": external,
                "开发站点": "、".join(development),
                "指标": target,
                **selected,
            })
        rules_by_external_station[external] = target_rules

    consensus_rules: Dict[str, str] = {}
    for target in RUN_TARGETS:
        selected_ids = [rules_by_external_station[station][target] for station in rules_by_external_station]
        consensus_rules[target] = Counter(selected_ids).most_common(1)[0][0]

    return {
        "locked": True,
        "selection_data": "development_station_validation_only",
        "test_data_used_for_rule_selection": False,
        "rules_by_external_station": rules_by_external_station,
        "consensus_rules": consensus_rules,
        "fold_table": fold_rows,
    }


def experiment_e2_loso_rule_validation() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    output_dir = ensure_dir(OUTPUT_ROOT / "E2_留一站点规则验证")
    validation_results = load_e1_results_file()
    rules = build_locked_rules(validation_results)
    save_json(output_dir / "E2_锁定规则.json", rules)

    rows: List[Dict[str, Any]] = []
    prediction_tables: List[pd.DataFrame] = []
    for external, target_rules in rules["rules_by_external_station"].items():
        for target in RUN_TARGETS:
            comparisons = [
                ("Baseline", BASELINE_IDS[target]),
                ("LockedRule", target_rules[target]),
            ]
            for role, exp_id in comparisons:
                print(f"[E2] 外部站点={external} | {target} | {role} | {exp_id}")
                result, predictions = run_experiment(
                    station=external,
                    spec=spec_by_id(exp_id),
                    seed=RULE_DEVELOPMENT_SEED,
                    model_type=MAIN_MODEL,
                    evaluation_stage="test",
                    return_predictions=True,
                )
                result["方案类别"] = role
                result["规则来源"] = "其余四站点验证集"
                rows.append(result)
                if predictions is not None:
                    predictions["方案类别"] = role
                    prediction_tables.append(predictions)

    results = pd.DataFrame(rows)
    predictions = pd.concat(prediction_tables, ignore_index=True) if prediction_tables else pd.DataFrame()
    improvements: List[Dict[str, Any]] = []
    for (station, target), group in results.groupby(["站点", "指标"]):
        baseline = group[group["方案类别"].eq("Baseline")]
        locked = group[group["方案类别"].eq("LockedRule")]
        if baseline.empty or locked.empty:
            continue
        base = baseline.iloc[0]
        prop = locked.iloc[0]
        improvements.append({
            "站点": station,
            "指标": target,
            "锁定实验编号": prop["实验编号"],
            "RMSE改善率/%": relative_improvement(float(base["Test_RMSE"]), float(prop["Test_RMSE"])),
            "MAE改善率/%": relative_improvement(float(base["Test_MAE"]), float(prop["Test_MAE"])),
            "R2变化": float(prop["Test_R2"] - base["Test_R2"]),
        })
    improvement_df = pd.DataFrame(improvements)
    results.to_csv(output_dir / "E2_外部站点测试结果.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(output_dir / "E2_外部站点预测明细.csv", index=False, encoding="utf-8-sig")
    improvement_df.to_csv(output_dir / "E2_外部站点改善率.csv", index=False, encoding="utf-8-sig")
    save_excel(output_dir / "E2_留一站点规则验证.xlsx", {
        "锁定规则": pd.DataFrame(rules["fold_table"]),
        "外部测试结果": results,
        "改善率": improvement_df,
        "预测明细": predictions,
    })
    return results, rules


def load_locked_rules() -> Dict[str, Any]:
    return load_locked_rules_file()


def main() -> None:
    validate_basic_configuration(require_tensorflow=True)
    print("开始运行E2：留一站点规则锁定与外部测试")
    experiment_e2_loso_rule_validation()
    print("E2运行完成。")


if __name__ == "__main__":
    main()
