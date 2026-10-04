import numpy as np
import pandas as pd

# ============================================================
# Transform event time
# ============================================================

def transform_event_time_for_matching(
    df,
    cohort_col="cohort",
    event_col="event_time",
    target_months=[1, 2, 3, 11, 12],
    pre_start=-1,
    new_event_col="new_event_time"
):
    df = df.copy()

    if pd.api.types.is_period_dtype(df[cohort_col]):
        cohort_date = df[cohort_col].dt.to_timestamp()
    else:
        cohort_date = pd.to_datetime(df[cohort_col], errors="coerce")

    df["cohort_month"] = cohort_date.dt.month

    df["cohort_event_month"] = (
        (df["cohort_month"] + df[event_col] - 1) % 12
    ) + 1

    df["target_month_flag"] = (
        df["cohort_event_month"].isin(target_months).astype(int)
    )

    df[new_event_col] = pd.NA

    def reindex(g):
        g = g.copy()

        pre_times = (
            g.loc[
                (g[event_col] < 0) &
                (g["target_month_flag"] == 1),
                event_col
            ]
            .drop_duplicates()
            .sort_values(ascending=False)
            .tolist()
        )

        pre_map = {
            old_t: new_t
            for old_t, new_t in zip(
                pre_times,
                range(pre_start, pre_start - len(pre_times), -1)
            )
        }

        post_times = (
            g.loc[
                (g[event_col] >= 0) &
                (g["target_month_flag"] == 1),
                event_col
            ]
            .drop_duplicates()
            .sort_values()
            .tolist()
        )

        post_map = {
            old_t: new_t
            for old_t, new_t in zip(
                post_times,
                range(0, len(post_times))
            )
        }

        time_map = {**pre_map, **post_map}

        g.loc[g[event_col].isin(time_map.keys()), new_event_col] = (
            g.loc[g[event_col].isin(time_map.keys()), event_col].map(time_map)
        )

        return g

    df = df.groupby(cohort_col, group_keys=False).apply(reindex)
    df[new_event_col] = df[new_event_col].astype("Int64")

    return df



def prepare_high_price_timing(df):
    df = transform_event_time_for_matching(
        df,
        cohort_col="cohort",
        event_col="event_time",
        target_months=[1, 2, 3, 11, 12],
        pre_start=-1,
        new_event_col="new_event_time"
    )

    df = df.dropna(subset=["new_event_time"]).copy()
    df["new_event_time"] = df["new_event_time"].astype(int)

    df["post"] = (df["new_event_time"] >= 0).astype(int)
    df["D"] = df["treatment_x"] * df["post"]

    return df