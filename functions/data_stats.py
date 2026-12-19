import pandas as pd


def collect_base_short_stats(df: pd.DataFrame) -> dict:
    print('Collecting statistics...')

    collected_stats = {
        "row_number": df.shape[0],
        "column_number": len(df.columns),
        "column_names": df.columns.tolist(),
        "column_types": df.dtypes.astype(str).to_dict()
    }

    return collected_stats


def collect_base_stats(df: pd.DataFrame) -> dict:
    print('Collecting statistics...')

    collected_stats = {
        "row_number": df.shape[0],
        "column_number": len(df.columns),
        "column_names": df.columns.tolist(),
        "column_types": df.dtypes.astype(str).to_dict(),
        "na_values_number_overall": df.isna().sum().sum(),
        "duplicated_number": df.duplicated().sum(),
    }

    collected_stats['columns'] = {}
    for col in df.columns:
        collected_stats["columns"][col] = {}

    col_num = df.select_dtypes(include="number")
    col_str = df.select_dtypes(include=["object", "category", "string"])

    for col in df.columns:
        col_vals = df.loc[:,col]
        collected_stats['columns'][col]["na_values_number"] = col_vals.isna().sum()
        collected_stats['columns'][col]["na_percentage"] = (col_vals.isna().mean()*100).round(2)
        if col in col_num:
            collected_stats['columns'][col]["min"] = col_vals.min()
            collected_stats['columns'][col]["max"] = col_vals.max()
            collected_stats['columns'][col]["mean"] = col_vals.mean()
            collected_stats['columns'][col]["median"] = col_vals.median()
            collected_stats['columns'][col]["std"] = col_vals.std()
            q1_col = col_vals.quantile(0.25)
            q3_col = col_vals.quantile(0.75)
            iqr_col = q3_col-q1_col
            resid_threshold = [q1_col-1.5*iqr_col, q3_col+1.5*iqr_col]
            resid_count = ((col_vals < resid_threshold[0]) | (col_vals > resid_threshold[-1])).sum()
            collected_stats['columns'][col]["Q1"] = q1_col
            collected_stats['columns'][col]["Q3"] = q3_col
            collected_stats['columns'][col]["IQR"] = iqr_col
            collected_stats['columns'][col]["residuals"] = resid_count
        elif col in col_str:
            collected_stats['columns'][col]["unique_values"] = col_vals.nunique()
            collected_stats['columns'][col]["top5_by_freq"] = col_vals.value_counts().head(5).to_dict()

    return collected_stats


def collect_stats_for_hypothesis(df: pd.DataFrame) -> dict:
    print('Collecting statistics...')

    collected_stats = {
        "row_number": df.shape[0],
        "column_number": len(df.columns),
        "column_names": df.columns.tolist(),
        "column_types": df.dtypes.astype(str).to_dict(),
        "na_values_number_overall": df.isna().sum().sum(),
        "duplicated_number": df.duplicated().sum(),
    }

    collected_stats['columns'] = {}
    for col in df.columns:
        collected_stats["columns"][col] = {}

    col_num = df.select_dtypes(include="number")
    col_str = df.select_dtypes(include=["object", "category", "string"])

    for col in df.columns:
        col_vals = df.loc[:, col]
        collected_stats['columns'][col]["na_values_number"] = col_vals.isna().sum()
        collected_stats['columns'][col]["na_percentage"] = (col_vals.isna().mean() * 100).round(2)
        if col in col_num:
            collected_stats['columns'][col]["min"] = col_vals.min()
            collected_stats['columns'][col]["max"] = col_vals.max()
            collected_stats['columns'][col]["mean"] = col_vals.mean()
            collected_stats['columns'][col]["median"] = col_vals.median()
            collected_stats['columns'][col]["std"] = col_vals.std()
            q1_col = col_vals.quantile(0.25)
            q3_col = col_vals.quantile(0.75)
            iqr_col = q3_col - q1_col
            resid_threshold = [q1_col - 1.5 * iqr_col, q3_col + 1.5 * iqr_col]
            resid_count = ((col_vals < resid_threshold[0]) | (col_vals > resid_threshold[-1])).sum()
            collected_stats['columns'][col]["Q1"] = q1_col
            collected_stats['columns'][col]["Q3"] = q3_col
            collected_stats['columns'][col]["IQR"] = iqr_col
            collected_stats['columns'][col]["residuals"] = resid_count

            for group_col in col_str:
                if not (2 <= df[group_col].nunique(dropna=True) <= 50):
                    continue
                top_values = df[group_col].value_counts().head(10).index
                collected_stats['columns'][col][f'mean_by_best_{group_col}'] = (
                    df[df[group_col].isin(top_values)].groupby(group_col)[col].mean().round(2).to_dict()
                )

        elif col in col_str:
            collected_stats['columns'][col]["unique_values"] = col_vals.nunique()
            collected_stats['columns'][col]["top5_by_freq"] = col_vals.value_counts().head(5).to_dict()

    collected_stats["correlation_num_cols"] = df.select_dtypes(include="number").corr().round(2).to_dict()

    return collected_stats


def detect_date_column(df: pd.DataFrame) -> str | None:
    cols = df.columns
    date_cols = cols.str.contains('date|dt', case=False)
    if True in date_cols:
        return cols[date_cols][0]
    return None


def collect_stats_anomalies(df: pd.DataFrame, metric: str, start_period: str, end_period: str) -> dict | str:
    def parse_date(date_str: str) -> pd.Timestamp:
        date_str = str(date_str).strip()

        known_formats = [
            "%d-%m-%Y",
            "%d.%m.%Y",
            "%d/%m/%Y",
            "%Y-%m-%d",
            "%Y.%m.%d",
            "%Y/%m/%d",
        ]
        for fmt in known_formats:
            try:
                return pd.to_datetime(date_str, format=fmt)
            except ValueError:
                continue
        parsed = pd.to_datetime(date_str, dayfirst=True, errors="coerce")
        if pd.isna(parsed):
            raise ValueError(f"Couldn`t parse '{date_str}'. Try using these formats: DD-MM-YYYY or YYYY-MM-DD.")
        return parsed


    def pct_change(curr: float, base: float) -> float | None:
        if base == 0 or pd.isna(base):
            return None
        return round(((curr - base) / abs(base)) * 100, 2)

    print('Collecting statistics...')

    date_col = detect_date_column(df)
    if date_col is None:
        return "Dataset has no dates."

    df[date_col] = pd.to_datetime(df[date_col], dayfirst=False, errors='coerce')
    df = df.dropna(subset=[date_col])

    try:
        start_period = parse_date(start_period)
        end_period = parse_date(end_period)
    except ValueError as e:
        return str(e)

    if start_period > end_period:
        start_period, end_period = end_period, start_period

    mask_period = (df[date_col] >= start_period) & (df[date_col] <= end_period)
    df_period = df[mask_period]
    if df_period.empty:
        return "The specified period doesn`t exist."

    period_days = (end_period - start_period).days + 1
    start_base = start_period - pd.Timedelta(days=period_days)
    end_base = start_period - pd.Timedelta(days=1)
    mask_period = (df[date_col] >= start_base) & (df[date_col] <= end_base)
    df_outside_period = df[mask_period]
    if df_outside_period.empty:
        return "The specified period has nothing to compare with."

    p_mean, o_mean = float(df_period[metric].mean()), float(df_outside_period[metric].mean())
    p_sum, o_sum = float(df_period[metric].sum()), float(df_outside_period[metric].sum())

    collected_stats = {
        "metric": metric,
        "date_column": date_col,
        "target_period": {"start": start_period, "end": end_period, "rows": len(df_period)},
        "baseline_period": {"start": df[date_col].min(), "end": start_period, "rows": len(df_outside_period)},
        "overall_comparison": {
            "period_mean": round(p_mean, 4),
            "baseline_mean": round(o_mean, 4),
            "mean_delta_pct": pct_change(p_mean, o_mean),
            "period_sum": round(p_sum, 4),
            "baseline_sum": round(o_sum, 4),
            "sum_delta_pct": pct_change(p_sum, o_sum),
        },
        "segment_breakdowns": {},
    }

    col_str = df.select_dtypes(include=["object", "category", "string", "bool"])

    for col in df.columns:
        if col in col_str and col != date_col:
            col_vals = df.loc[:, col]

            unique_vals = col_vals.nunique(dropna=True)
            if not (2 <= unique_vals <= 20):
                continue

            p_grp = df_period.groupby(col)[metric].agg(["count", "mean", "sum"])
            b_grp = df_outside_period.groupby(col)[metric].agg(["count", "mean", "sum"])
            merged = p_grp.join(b_grp, lsuffix="_period", rsuffix="_baseline", how="outer").fillna(0)
            segments = []
            for seg_name, row in merged.iterrows():
                segments.append({
                    "segment": str(seg_name),
                    "period_count": int(row["count_period"]),
                    "baseline_count": int(row["count_baseline"]),
                    "period_mean": round(float(row["mean_period"]), 4),
                    "baseline_mean": round(float(row["mean_baseline"]), 4),
                    "mean_delta_pct": pct_change(row["mean_period"], row["mean_baseline"]),
                    "period_sum": round(float(row["sum_period"]), 4),
                    "baseline_sum": round(float(row["sum_baseline"]), 4),
                })
            segments.sort(key=lambda x: abs(x["mean_delta_pct"] or 0), reverse=True)
            collected_stats["segment_breakdowns"][col] = segments[:10]

    return collected_stats


def collect_stats(df: pd.DataFrame, type_process='', anomaly_data=[]) -> dict:
    if len(anomaly_data) > 0:
        response = collect_stats_anomalies(df, anomaly_data[0], anomaly_data[1], anomaly_data[2])
        if type(response) is not dict:
            return response
        else:
            collected_stats = response
    elif type_process == 'h':
        collected_stats = collect_stats_for_hypothesis(df)
    elif type_process == 'nlp':
        collected_stats = collect_base_short_stats(df)
    else:
        collected_stats = collect_base_stats(df)

    return collected_stats

















