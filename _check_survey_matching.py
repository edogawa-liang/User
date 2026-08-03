from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from typing import List, Optional
from pyspark.sql import DataFrame
from pyspark.sql import functions as F




def check_survey_balance(
    data: pd.DataFrame,
    treatment_col: str,
    columns: Optional[Sequence[str]] = None,
    categorical_cols: Optional[Sequence[str]] = None,
    weight_col: Optional[str] = None,
    threshold: float = 0.10,
    dropna_treatment: bool = True,
    plot: bool = True,
) -> tuple[pd.DataFrame, Optional[plt.Figure]]:
    """
    Calculate standardized mean differences between treatment and control.

    Parameters
    ----------
    data:
        DataFrame with one row per respondent.

    treatment_col:
        Binary treatment column coded as 0/1.
        Example: tariff = 1 for tariff, 0 for no tariff.

    columns:
        Survey variables to check.
        If None, all columns except treatment_col and weight_col are used.

    categorical_cols:
        Variables to treat as categorical.
        They are expanded into category indicators and an SMD is calculated
        for each category.

        If None, object/category/bool columns are automatically treated
        as categorical.

    weight_col:
        Optional matching-weight column.
        For one-to-one matching without replacement, weights are often 1.
        For matching with replacement, use the actual matching weights.

    threshold:
        Absolute-SMD threshold used to label imbalance.

    dropna_treatment:
        Remove rows with missing treatment values.

    plot:
        Whether to return a Love plot.

    Returns
    -------
    balance_table:
        DataFrame containing group means/proportions, SMD, absolute SMD,
        missingness and balance status.

    figure:
        Love plot figure, or None if plot=False.
    """

    df = data.copy()

    required = [treatment_col]
    if weight_col is not None:
        required.append(weight_col)

    missing_required = [c for c in required if c not in df.columns]
    if missing_required:
        raise KeyError(f"Missing required columns: {missing_required}")

    if dropna_treatment:
        df = df.loc[df[treatment_col].notna()].copy()

    treatment_values = set(
        pd.to_numeric(df[treatment_col], errors="coerce")
        .dropna()
        .unique()
    )

    if not treatment_values.issubset({0, 1}):
        raise ValueError(
            f"{treatment_col!r} must be coded as 0/1. "
            f"Observed values: {sorted(treatment_values)}"
        )

    df[treatment_col] = pd.to_numeric(
        df[treatment_col], errors="coerce"
    ).astype(int)

    if weight_col is None:
        internal_weight = "__balance_weight__"
        df[internal_weight] = 1.0
    else:
        internal_weight = weight_col
        df[internal_weight] = pd.to_numeric(
            df[internal_weight], errors="coerce"
        )

        if (df[internal_weight].dropna() < 0).any():
            raise ValueError("Weights must be non-negative.")

        df = df.loc[
            df[internal_weight].notna()
            & (df[internal_weight] > 0)
        ].copy()

    if columns is None:
        excluded = {treatment_col, internal_weight}
        if weight_col is not None:
            excluded.add(weight_col)

        columns = [
            c for c in df.columns
            if c not in excluded
        ]
    else:
        columns = list(columns)

    missing_columns = [c for c in columns if c not in df.columns]
    if missing_columns:
        raise KeyError(f"Columns not found: {missing_columns}")

    if categorical_cols is None:
        categorical_cols = [
            c for c in columns
            if (
                pd.api.types.is_object_dtype(df[c])
                or isinstance(df[c].dtype, pd.CategoricalDtype)
                or pd.api.types.is_bool_dtype(df[c])
            )
        ]
    else:
        categorical_cols = list(categorical_cols)

    unknown_categorical = [
        c for c in categorical_cols if c not in columns
    ]
    if unknown_categorical:
        raise ValueError(
            "categorical_cols must also appear in columns: "
            f"{unknown_categorical}"
        )

    continuous_cols = [
        c for c in columns if c not in categorical_cols
    ]

    def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
        valid = np.isfinite(x) & np.isfinite(w)
        if valid.sum() == 0:
            return np.nan

        x_valid = x[valid]
        w_valid = w[valid]

        weight_sum = w_valid.sum()
        if weight_sum <= 0:
            return np.nan

        return float(np.sum(w_valid * x_valid) / weight_sum)

    def weighted_variance(x: np.ndarray, w: np.ndarray) -> float:
        valid = np.isfinite(x) & np.isfinite(w)
        if valid.sum() <= 1:
            return np.nan

        x_valid = x[valid]
        w_valid = w[valid]

        weight_sum = w_valid.sum()
        if weight_sum <= 0:
            return np.nan

        mean = np.sum(w_valid * x_valid) / weight_sum

        return float(
            np.sum(w_valid * (x_valid - mean) ** 2) / weight_sum
        )

    def smd_for_numeric(
        x: pd.Series,
        treatment: pd.Series,
        weights: pd.Series,
    ) -> dict:
        x_num = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
        t = treatment.to_numpy(dtype=int)
        w = weights.to_numpy(dtype=float)

        treated = t == 1
        control = t == 0

        mean_treated = weighted_mean(x_num[treated], w[treated])
        mean_control = weighted_mean(x_num[control], w[control])

        var_treated = weighted_variance(x_num[treated], w[treated])
        var_control = weighted_variance(x_num[control], w[control])

        pooled_sd = np.sqrt(
            (var_treated + var_control) / 2
        )

        if not np.isfinite(pooled_sd) or pooled_sd == 0:
            smd = (
                0.0
                if np.isclose(mean_treated, mean_control, equal_nan=False)
                else np.nan
            )
        else:
            smd = (mean_treated - mean_control) / pooled_sd

        return {
            "treated_mean_or_prop": mean_treated,
            "control_mean_or_prop": mean_control,
            "smd": smd,
        }

    results: list[dict] = []

    treatment = df[treatment_col]
    weights = df[internal_weight]

    # Continuous, binary numeric and ordinal variables
    for col in continuous_cols:
        numeric_result = smd_for_numeric(
            df[col],
            treatment,
            weights,
        )

        results.append({
            "variable": col,
            "original_variable": col,
            "level": None,
            "type": "numeric",
            **numeric_result,
            "treated_missing_rate": float(
                df.loc[treatment == 1, col].isna().mean()
            ),
            "control_missing_rate": float(
                df.loc[treatment == 0, col].isna().mean()
            ),
        })

    # Categorical variables: one SMD per category
    for col in categorical_cols:
        levels = pd.Series(df[col].dropna().unique()).tolist()

        try:
            levels = sorted(levels)
        except TypeError:
            levels = sorted(levels, key=lambda value: str(value))

        for level in levels:
            indicator = (df[col] == level).astype(float)
            indicator.loc[df[col].isna()] = np.nan

            categorical_result = smd_for_numeric(
                indicator,
                treatment,
                weights,
            )

            results.append({
                "variable": f"{col} = {level}",
                "original_variable": col,
                "level": level,
                "type": "categorical_level",
                **categorical_result,
                "treated_missing_rate": float(
                    df.loc[treatment == 1, col].isna().mean()
                ),
                "control_missing_rate": float(
                    df.loc[treatment == 0, col].isna().mean()
                ),
            })

    balance_table = pd.DataFrame(results)

    if balance_table.empty:
        raise ValueError("No valid variables were available for SMD calculation.")

    balance_table["abs_smd"] = balance_table["smd"].abs()
    balance_table["balanced"] = (
        balance_table["abs_smd"] < threshold
    )

    balance_table["balance_status"] = np.select(
        [
            balance_table["abs_smd"] < threshold,
            balance_table["abs_smd"] < 0.20,
        ],
        [
            f"|SMD| < {threshold:.2f}",
            f"{threshold:.2f} ≤ |SMD| < 0.20",
        ],
        default="|SMD| ≥ 0.20",
    )

    balance_table = balance_table.sort_values(
        "abs_smd",
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)

    figure = None

    if plot:
        plot_data = balance_table.dropna(subset=["abs_smd"]).copy()

        figure_height = max(5, 0.30 * len(plot_data))
        figure, ax = plt.subplots(figsize=(9, figure_height))

        y_positions = np.arange(len(plot_data))

        ax.scatter(
            plot_data["abs_smd"],
            y_positions,
            s=35,
        )

        ax.axvline(
            threshold,
            linestyle="--",
            linewidth=1,
            label=f"|SMD| = {threshold:.2f}",
        )

        ax.axvline(
            0.20,
            linestyle=":",
            linewidth=1,
            label="|SMD| = 0.20",
        )

        ax.set_yticks(y_positions)
        ax.set_yticklabels(plot_data["variable"])
        ax.invert_yaxis()

        ax.set_xlabel("Absolute standardized mean difference")
        ax.set_ylabel("")
        ax.set_title("Survey-variable balance in matched survey subsample")
        ax.legend()
        figure.tight_layout()

    return balance_table, figure