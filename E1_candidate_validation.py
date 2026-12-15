# -*- coding: utf-8 -*-
"""E1：20组候选预处理因子消融"""

from ei_common import *

# ==============================================================================
# 5. E1：候选预处理消融，只评价验证集
# ==============================================================================

def experiment_e1_ablation() -> pd.DataFrame:
    output_dir = ensure_dir(OUTPUT_ROOT / "E1_候选预处理因子消融")
    rows: List[Dict[str, Any]] = []
    for station in RUN_STATIONS:
        for spec in get_candidate_specs(horizon=1):
            if spec.target not in RUN_TARGETS:
                continue
            print(f"[E1] {station} | {spec.exp_id} | {spec.method}")
            try:
                result, _ = run_experiment(
                    station=station,
                    spec=spec,
                    seed=RULE_DEVELOPMENT_SEED,
                    model_type=MAIN_MODEL,
                    evaluation_stage="val",
                    return_predictions=False,
                )
                rows.append(result)
            except Exception as exc:
                print(f"  跳过：{exc}")
                rows.append({
                    "站点": station,
                    "指标": spec.target,
                    "实验编号": spec.exp_id,
                    "方法": spec.method,
                    "模型": MAIN_MODEL,
                    "错误": str(exc),
                })
    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "E1_验证集单次结果.csv", index=False, encoding="utf-8-sig")
    valid = results[results.get("Val_RMSE", pd.Series(index=results.index, dtype=float)).notna()].copy()
    summary = pd.DataFrame()
    if not valid.empty:
        summary = valid.groupby(["指标", "实验编号", "方法"], as_index=False).agg(
            开发站点数=("站点", "nunique"),
            Val_RMSE均值=("Val_RMSE", "mean"),
            Val_RMSE中位数=("Val_RMSE", "median"),
            Val_MAE均值=("Val_MAE", "mean"),
            Val_R2均值=("Val_R2", "mean"),
        )
    save_excel(output_dir / "E1_候选预处理因子消融.xlsx", {"单次结果": results, "跨站点汇总": summary})
    return results


def load_e1_results() -> pd.DataFrame:
    return load_e1_results_file()


# ==============================================================================


def main() -> None:
    validate_basic_configuration(require_tensorflow=True)
    print("开始运行E1：20组候选预处理因子消融")
    experiment_e1_ablation()
    print("E1运行完成。")


if __name__ == "__main__":
    main()
