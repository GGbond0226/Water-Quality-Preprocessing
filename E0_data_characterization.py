# -*- coding: utf-8 -*-
r"""
E0：五站点训练期真实观测统计诊断（统一完整日历，不使用STL）
======================================================================

修正内容：
1. 所有站点统一重索引到固定训练期：2021-03-02至2024-06-07，
   即[START_DATE, TRAIN_END_DATE)共1194个自然日。
2. 站点正式记录开始前以及中间缺失日期均按“未观测”计入缺失率，避免
   不同站点因实际文件起始日期不同而出现训练期日历天数不一致。
3. 月度覆盖率也在同一完整自然日历上计算。
4. 保留原有统计特征、自然日ACF、P90高值事件和14 d建模窗口可用性。
5. 因数据存在较长连续缺失，不进行STL分解。
"""

from ei_common import *


def fixed_training_calendar_index() -> pd.DatetimeIndex:
    """返回所有站点统一使用的完整训练期自然日日历。"""
    start = pd.Timestamp(START_DATE)
    end_exclusive = pd.Timestamp(TRAIN_END_DATE)
    if end_exclusive <= start:
        raise ValueError(
            f"训练期日期配置错误：START_DATE={START_DATE}, "
            f"TRAIN_END_DATE={TRAIN_END_DATE}"
        )
    index = pd.date_range(
        start=start,
        end=end_exclusive - pd.Timedelta(days=1),
        freq="D",
        name="监测时间",
    )
    return index


def get_station_target_training_calendar(
    station: str,
    target: str,
) -> Tuple[pd.Series, pd.DataFrame]:
    """
    将站点真实观测重索引到统一完整训练日历。

    返回：
    1. 完整训练日历上的真实观测序列；
    2. 站点原始观测表，用于记录实际数据起止日期。
    """
    observed_df = load_station_observed_data(station)
    if target not in observed_df.columns:
        raise ValueError(f"{station}真实观测文件缺少指标列：{target}")
    calendar_index = fixed_training_calendar_index()
    raw_series = pd.to_numeric(observed_df[target], errors="coerce").sort_index()
    calendar_series = raw_series.reindex(calendar_index)
    calendar_series.name = target
    return calendar_series, observed_df


def longest_missing_run(observed: pd.Series) -> int:
    longest = current = 0
    for flag in observed.fillna(False).astype(bool):
        current = 0 if flag else current + 1
        longest = max(longest, current)
    return longest


def safe_ratio(numerator: float, denominator: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator == 0:
        return np.nan
    return float(numerator / denominator)


def calendar_lag_correlation(
    series: pd.Series,
    lag_days: int,
    min_pairs: int = E0_ACF_MIN_PAIRS,
) -> Tuple[float, int]:
    """按自然日对齐计算滞后相关，缺失日期不压缩时间轴。"""
    daily = pd.to_numeric(series, errors="coerce").sort_index().asfreq("D")
    paired = pd.concat(
        [daily.rename("current"), daily.shift(lag_days).rename("lagged")],
        axis=1,
    ).dropna()
    if len(paired) < min_pairs:
        return np.nan, int(len(paired))
    return float(paired["current"].corr(paired["lagged"])), int(len(paired))


def count_high_value_events(event_mask: pd.Series) -> Tuple[int, int, int]:
    """返回高值日数、事件次数和最长连续高值持续天数。"""
    mask = event_mask.fillna(False).astype(bool)
    event_count = 0
    longest = current = 0
    previous = False
    for flag in mask:
        if flag:
            current += 1
            longest = max(longest, current)
            if not previous:
                event_count += 1
        else:
            current = 0
        previous = bool(flag)
    return int(mask.sum()), int(event_count), int(longest)


def describe_station_target(station: str, target: str) -> Dict[str, Any]:
    calendar_series, observed_df = get_station_target_training_calendar(station, target)
    calendar_index = calendar_series.index
    observed_mask = calendar_series.notna()
    series = calendar_series.dropna()
    if len(series) < 30:
        raise ValueError(f"{station}-{target}训练期真实观测不足30天。")

    p25, p50, p75, p90, p95, p99 = np.percentile(
        series, [25, 50, 75, 90, 95, 99]
    )
    acf_values = {
        lag: calendar_lag_correlation(calendar_series, lag)
        for lag in [1, 7, 30, 365]
    }
    adjacent_diff_std = float(calendar_series.diff().std(ddof=1))
    high_days, high_events, high_longest = count_high_value_events(
        calendar_series >= float(p90)
    )

    source_index = observed_df.index

    return {
        "站点": station,
        "指标": target,
        "训练期起始": calendar_index.min(),
        "训练期结束": calendar_index.max(),
        "训练期日历天数": int(len(calendar_index)),
        "训练期真实观测日数": int(observed_mask.sum()),
        "日尺度缺失率/%": float((1.0 - observed_mask.mean()) * 100.0),
        "最长连续缺失/d": longest_missing_run(observed_mask),
        "站点文件索引首日": source_index.min() if len(source_index) else pd.NaT,
        "站点文件索引末日": source_index.max() if len(source_index) else pd.NaT,
        "训练期真实观测首日": series.index.min() if len(series) else pd.NaT,
        "训练期真实观测末日": series.index.max() if len(series) else pd.NaT,
        "均值": float(series.mean()),
        "中位数": float(series.median()),
        "标准差": float(series.std(ddof=1)),
        "IQR": float(p75 - p25),
        "偏度": float(series.skew()),
        "峰度": float(series.kurt()),
        "CV": safe_ratio(float(series.std(ddof=1)), abs(float(series.mean()))),
        "P90_P50": safe_ratio(float(p90), float(p50)),
        "P95_P50": safe_ratio(float(p95), float(p50)),
        "P99_P50": safe_ratio(float(p99), float(p50)),
        "最大值_中位数": safe_ratio(float(series.max()), float(p50)),
        "最大值_P99": safe_ratio(float(series.max()), float(p99)),
        "ACF_lag1": acf_values[1][0],
        "ACF_lag1有效日期对数": acf_values[1][1],
        "ACF_lag7": acf_values[7][0],
        "ACF_lag7有效日期对数": acf_values[7][1],
        "ACF_lag30": acf_values[30][0],
        "ACF_lag30有效日期对数": acf_values[30][1],
        "ACF_lag365": acf_values[365][0],
        "ACF_lag365有效日期对数": acf_values[365][1],
        "相邻自然日一阶差分标准差": adjacent_diff_std,
        "训练期P90高值日数": high_days,
        "训练期P90高值事件次数": high_events,
        "训练期P90高值最长持续/d": high_longest,
        "统一日历说明": (
            f"统一重索引到{calendar_index.min().date()}至"
            f"{calendar_index.max().date()}，文件起始前无记录日期按缺失处理。"
        ),
        "季节性诊断说明": (
            "因存在长连续缺失，不使用STL；使用自然日ACF描述时间相关性。"
        ),
    }


def make_monthly_coverage_table() -> pd.DataFrame:
    """在统一完整训练日历上计算每月真实观测覆盖率。"""
    rows: List[Dict[str, Any]] = []
    calendar_index = fixed_training_calendar_index()
    for station in RUN_STATIONS:
        observed = load_station_observed_data(station)
        for target in RUN_TARGETS:
            if target not in observed.columns:
                raise ValueError(f"{station}真实观测文件缺少指标列：{target}")
            series = pd.to_numeric(
                observed[target], errors="coerce"
            ).reindex(calendar_index)
            for month, group in series.groupby(calendar_index.to_period("M")):
                rows.append({
                    "站点": station,
                    "指标": target,
                    "月份": str(month),
                    "日历天数": int(len(group)),
                    "真实观测日数": int(group.notna().sum()),
                    "缺失日数": int(group.isna().sum()),
                    "月度覆盖率/%": float(group.notna().mean() * 100.0),
                    "日历口径": "统一完整训练期自然日历",
                })
    return pd.DataFrame(rows)


def make_model_window_availability_table() -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for station in RUN_STATIONS:
        for target in RUN_TARGETS:
            try:
                data = build_dataset(station, spec_by_id(BASELINE_IDS[target], horizon=1))
                for stage in ["train", "val", "test"]:
                    rows.append({
                        "站点": station,
                        "指标": target,
                        "数据集": stage,
                        "最终可用建模样本数": int(len(data["stages"][stage]["X"])),
                        "输入窗口长度/d": MODEL_LOOKBACK_DAYS,
                        "输入窗口完整率阈值": MIN_INPUT_WINDOW_COMPLETENESS,
                        "最大连续缺失阈值/d": MAX_INPUT_WINDOW_GAP_DAYS,
                    })
            except Exception as exc:
                rows.append({
                    "站点": station,
                    "指标": target,
                    "数据集": "error",
                    "最终可用建模样本数": 0,
                    "输入窗口长度/d": MODEL_LOOKBACK_DAYS,
                    "输入窗口完整率阈值": MIN_INPUT_WINDOW_COMPLETENESS,
                    "最大连续缺失阈值/d": MAX_INPUT_WINDOW_GAP_DAYS,
                    "错误": str(exc),
                })
    return pd.DataFrame(rows)








def experiment_e0_statistics() -> pd.DataFrame:
    output_dir = ensure_dir(OUTPUT_ROOT / "E0_统计诊断")
    rows: List[Dict[str, Any]] = []
    for station in RUN_STATIONS:
        for target in RUN_TARGETS:
            print(f"[E0] {station} | {target}")
            rows.append(describe_station_target(station, target))

    results = pd.DataFrame(rows)
    monthly_coverage = make_monthly_coverage_table()
    window_availability = make_model_window_availability_table()
    results.to_csv(output_dir / "E0_站点指标统计特征.csv", index=False, encoding="utf-8-sig")
    monthly_coverage.to_csv(output_dir / "E0_训练期月度观测覆盖率.csv", index=False, encoding="utf-8-sig")
    window_availability.to_csv(output_dir / "E0_建模窗口可用性.csv", index=False, encoding="utf-8-sig")
    save_excel(
        output_dir / "E0_统计诊断完整结果.xlsx",
        {"统计特征": results, "月度覆盖率": monthly_coverage, "建模窗口可用性": window_availability},
    )
    return results


def main() -> None:
    validate_basic_configuration(require_tensorflow=False)
    print("开始运行E0：统一完整训练日历统计诊断（已删除STL）")
    experiment_e0_statistics()
    print(f"E0完成：{OUTPUT_ROOT / 'E0_统计诊断'}")


if __name__ == "__main__":
    main()
