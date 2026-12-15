# -*- coding: utf-8 -*-
"""E4：多随机种子稳定性"""

from ei_common import *

# 8. E4：多随机种子稳定性
# ==============================================================================

def summarize_mean_std(results: pd.DataFrame, group_columns: List[str], prefix: str = "Test") -> pd.DataFrame:
    metric_columns = [f"{prefix}_RMSE", f"{prefix}_MAE", f"{prefix}_R2", f"{prefix}_MAPE", f"{prefix}_nRMSE_IQR", f"{prefix}_MASE"]
    available_metrics = [metric for metric in metric_columns if metric in results.columns]
    rows: List[Dict[str, Any]] = []
    for keys, group in results.groupby(group_columns, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {column: value for column, value in zip(group_columns, keys)}
        row["重复次数"] = int(len(group))
        for metric in available_metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1)) if len(group) >= 2 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def experiment_e4_multi_seed() -> Tuple[pd.DataFrame, pd.DataFrame]:
    output_dir = ensure_dir(OUTPUT_ROOT / "E4_多随机种子")
    rules = load_locked_rules_file()["rules_by_external_station"]
    rows: List[Dict[str, Any]] = []
    for station in RUN_STATIONS:
        for target in RUN_TARGETS:
            locked_id = rules[station][target]
            for role, exp_id in [("Baseline", BASELINE_IDS[target]), ("LockedRule", locked_id)]:
                for seed in MULTI_SEEDS:
                    print(f"[E4] {station} | {target} | {role} | seed={seed}")
                    result, _ = run_experiment(
                        station=station,
                        spec=spec_by_id(exp_id),
                        seed=seed,
                        model_type=MAIN_MODEL,
                        evaluation_stage="test",
                    )
                    result["方案类别"] = role
                    rows.append(result)
    results = pd.DataFrame(rows)
    seed_summary = summarize_mean_std(
        results,
        ["站点", "指标", "方案类别", "实验编号", "方法", "模型"],
    )

    station_improvements: List[Dict[str, Any]] = []
    for (station, target), group in seed_summary.groupby(["站点", "指标"]):
        baseline = group[group["方案类别"].eq("Baseline")]
        locked = group[group["方案类别"].eq("LockedRule")]
        if baseline.empty or locked.empty:
            continue
        station_improvements.append({
            "站点": station,
            "指标": target,
            "RMSE改善率/%": relative_improvement(
                float(baseline.iloc[0]["Test_RMSE_mean"]),
                float(locked.iloc[0]["Test_RMSE_mean"]),
            ),
            "MAE改善率/%": relative_improvement(
                float(baseline.iloc[0]["Test_MAE_mean"]),
                float(locked.iloc[0]["Test_MAE_mean"]),
            ),
            "种子标准差_Baseline_RMSE": float(baseline.iloc[0]["Test_RMSE_std"]),
            "种子标准差_Locked_RMSE": float(locked.iloc[0]["Test_RMSE_std"]),
        })
    improvement_df = pd.DataFrame(station_improvements)
    results.to_csv(output_dir / "E4_多种子单次结果.csv", index=False, encoding="utf-8-sig")
    seed_summary.to_csv(output_dir / "E4_多种子mean_std.csv", index=False, encoding="utf-8-sig")
    improvement_df.to_csv(output_dir / "E4_站点级改善率.csv", index=False, encoding="utf-8-sig")
    save_excel(output_dir / "E4_多随机种子.xlsx", {
        "单次结果": results,
        "种子mean_std": seed_summary,
        "站点级改善": improvement_df,
    })
    return results, seed_summary


# ==============================================================================


def main() -> None:
    validate_basic_configuration(require_tensorflow=True)
    print("开始运行E4：多随机种子稳定性")
    experiment_e4_multi_seed()
    print("E4运行完成。")


if __name__ == "__main__":
    main()
