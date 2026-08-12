from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from typing import List, Optional



def check_survey_balance(
    data: pd.DataFrame,
    treatment_col: str,
    columns: Optional[Sequence[str]] = None,
    weight_col: Optional[str] = None,
    threshold: float = 0.10,
    dropna_treatment: bool = True,
    plot: bool = True,
) -> tuple[pd.DataFrame, Optional[plt.Figure]]:
    """
    Calculate standardized mean differences (SMDs)
    between treatment and control groups.

    Assumption
    ----------
    All survey covariates have already been:
        - encoded
        - one-hot encoded where necessary
        - imputed
        - optionally standardized

    Therefore, all selected covariates are treated as numeric.

    Parameters
    ----------
    data : pandas.DataFrame
        DataFrame with one row per respondent.

    treatment_col : str
        Binary treatment column coded as 0/1.

    columns : sequence of str, optional
        Variables to check.
        If None, all columns except treatment_col and weight_col
        are used.

    weight_col : str, optional
        Optional matching-weight column.

    threshold : float, default 0.10
        Absolute-SMD threshold used to define balance.

    dropna_treatment : bool, default True
        Whether to remove observations with missing treatment values.

    plot : bool, default True
        Whether to return a Love plot.

    Returns
    -------
    balance_table : pandas.DataFrame
        Table containing:
        - treated mean
        - control mean
        - SMD
        - absolute SMD
        - missing rates
        - balance status

    figure : matplotlib.figure.Figure or None
        Love plot if plot=True.
    """

    df = data.copy()

    # ========================================================
    # 1. Validate required columns
    # ========================================================

    required = [treatment_col]

    if weight_col is not None:
        required.append(weight_col)

    missing_required = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing_required:
        raise KeyError(
            f"Missing required columns: {missing_required}"
        )

    # ========================================================
    # 2. Treatment
    # ========================================================

    if dropna_treatment:
        df = df.loc[
            df[treatment_col].notna()
        ].copy()

    treatment_numeric = pd.to_numeric(
        df[treatment_col],
        errors="coerce",
    )

    treatment_values = set(
        treatment_numeric
        .dropna()
        .unique()
    )

    if not treatment_values.issubset({0, 1}):
        raise ValueError(
            f"{treatment_col!r} must be coded as 0/1. "
            f"Observed values: {sorted(treatment_values)}"
        )

    df[treatment_col] = (
        treatment_numeric
        .astype(int)
    )

    # ========================================================
    # 3. Weights
    # ========================================================

    if weight_col is None:

        internal_weight = "__balance_weight__"
        df[internal_weight] = 1.0

    else:

        internal_weight = weight_col

        df[internal_weight] = pd.to_numeric(
            df[internal_weight],
            errors="coerce",
        )

        if (
            df[internal_weight]
            .dropna()
            .lt(0)
            .any()
        ):
            raise ValueError(
                "Weights must be non-negative."
            )

        df = df.loc[
            df[internal_weight].notna()
            & (df[internal_weight] > 0)
        ].copy()

    # ========================================================
    # 4. Select variables
    # ========================================================

    if columns is None:

        excluded = {
            treatment_col,
            internal_weight,
        }

        if weight_col is not None:
            excluded.add(weight_col)

        columns = [
            column
            for column in df.columns
            if column not in excluded
        ]

    else:

        columns = list(columns)

    missing_columns = [
        column
        for column in columns
        if column not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Columns not found: {missing_columns}"
        )

    # ========================================================
    # 5. Helper functions
    # ========================================================

    def weighted_mean(
        x: np.ndarray,
        w: np.ndarray,
    ) -> float:

        valid = (
            np.isfinite(x)
            & np.isfinite(w)
        )

        if valid.sum() == 0:
            return np.nan

        x_valid = x[valid]
        w_valid = w[valid]

        weight_sum = w_valid.sum()

        if weight_sum <= 0:
            return np.nan

        return float(
            np.sum(w_valid * x_valid)
            / weight_sum
        )

    def weighted_variance(
        x: np.ndarray,
        w: np.ndarray,
    ) -> float:

        valid = (
            np.isfinite(x)
            & np.isfinite(w)
        )

        if valid.sum() <= 1:
            return np.nan

        x_valid = x[valid]
        w_valid = w[valid]

        weight_sum = w_valid.sum()

        if weight_sum <= 0:
            return np.nan

        mean = (
            np.sum(w_valid * x_valid)
            / weight_sum
        )

        return float(
            np.sum(
                w_valid
                * (x_valid - mean) ** 2
            )
            / weight_sum
        )

    def smd_for_numeric(
        x: pd.Series,
        treatment: pd.Series,
        weights: pd.Series,
    ) -> dict:

        x_num = pd.to_numeric(
            x,
            errors="coerce",
        ).to_numpy(dtype=float)

        t = treatment.to_numpy(
            dtype=int
        )

        w = weights.to_numpy(
            dtype=float
        )

        treated = t == 1
        control = t == 0

        mean_treated = weighted_mean(
            x_num[treated],
            w[treated],
        )

        mean_control = weighted_mean(
            x_num[control],
            w[control],
        )

        var_treated = weighted_variance(
            x_num[treated],
            w[treated],
        )

        var_control = weighted_variance(
            x_num[control],
            w[control],
        )

        pooled_sd = np.sqrt(
            (
                var_treated
                + var_control
            )
            / 2
        )

        if (
            not np.isfinite(pooled_sd)
            or pooled_sd == 0
        ):

            smd = (
                0.0
                if np.isclose(
                    mean_treated,
                    mean_control,
                    equal_nan=False,
                )
                else np.nan
            )

        else:

            smd = (
                mean_treated
                - mean_control
            ) / pooled_sd

        return {
            "treated_mean": mean_treated,
            "control_mean": mean_control,
            "smd": smd,
        }

    # ========================================================
    # 6. Calculate SMD for every encoded feature
    # ========================================================

    results = []

    treatment = df[treatment_col]
    weights = df[internal_weight]

    for column in columns:

        numeric_series = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        # Skip completely non-numeric variables
        if numeric_series.notna().sum() == 0:
            print(
                f"Warning: '{column}' contains no valid "
                "numeric values. Skipped."
            )
            continue

        numeric_result = smd_for_numeric(
            numeric_series,
            treatment,
            weights,
        )

        results.append({
            "variable": column,
            **numeric_result,
            "treated_missing_rate": float(
                numeric_series.loc[
                    treatment == 1
                ].isna().mean()
            ),
            "control_missing_rate": float(
                numeric_series.loc[
                    treatment == 0
                ].isna().mean()
            ),
        })

    # ========================================================
    # 7. Balance table
    # ========================================================

    balance_table = pd.DataFrame(
        results
    )

    if balance_table.empty:
        raise ValueError(
            "No valid numeric variables were "
            "available for SMD calculation."
        )

    balance_table["abs_smd"] = (
        balance_table["smd"].abs()
    )

    balance_table["balanced"] = (
        balance_table["abs_smd"]
        < threshold
    )

    balance_table["balance_status"] = (
        np.select(
            [
                balance_table["abs_smd"]
                < threshold,

                balance_table["abs_smd"]
                < 0.20,
            ],
            [
                f"|SMD| < {threshold:.2f}",

                (
                    f"{threshold:.2f} ≤ "
                    "|SMD| < 0.20"
                ),
            ],
            default="|SMD| ≥ 0.20",
        )
    )

    balance_table = (
        balance_table
        .sort_values(
            "abs_smd",
            ascending=False,
            na_position="last",
        )
        .reset_index(drop=True)
    )

    # ========================================================
    # 8. Love plot
    # ========================================================

    figure = None

    if plot:

        plot_data = (
            balance_table
            .dropna(
                subset=["abs_smd"]
            )
            .copy()
        )

        figure_height = max(
            5,
            0.30 * len(plot_data),
        )

        figure, ax = plt.subplots(
            figsize=(
                9,
                figure_height,
            )
        )

        y_positions = np.arange(
            len(plot_data)
        )

        ax.scatter(
            plot_data["abs_smd"],
            y_positions,
            s=35,
        )

        ax.axvline(
            threshold,
            linestyle="--",
            linewidth=1,
            label=(
                f"|SMD| = "
                f"{threshold:.2f}"
            ),
        )

        ax.axvline(
            0.20,
            linestyle=":",
            linewidth=1,
            label="|SMD| = 0.20",
        )

        ax.set_yticks(
            y_positions
        )

        ax.set_yticklabels(
            plot_data["variable"]
        )

        ax.invert_yaxis()

        ax.set_xlabel(
            "Absolute standardized mean difference"
        )

        ax.set_ylabel("")

        ax.set_title(
            "Survey-variable balance"
        )

        ax.legend()

        figure.tight_layout()

    return balance_table, figure