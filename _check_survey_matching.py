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
    variable_map: Optional[dict[str, str]] = None,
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

        # Map variable names for display
        plot_data["variable_label"] = (
            plot_data["variable"]
            .map(variable_map or {})
            .fillna(plot_data["variable"])
        )

        ax.set_yticklabels(
            plot_data["variable_label"]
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




import numpy as np
import pandas as pd
import statsmodels.api as sm



import numpy as np
import pandas as pd
import statsmodels.api as sm


def calculate_propensity_weights(
    data: pd.DataFrame,
    treatment_col: str,
    covariates: list[str],
    estimand: str = "ATT",
    group_col: str | None = None,
    propensity_col: str = "propensity_score",
    weight_col: str = "propensity_weight",
    clip: float = 1e-6,
):
    """
    Estimate propensity scores using logistic regression
    and construct propensity-score weights.

    If group_col is provided, estimate a separate model
    for each category of that variable.

    Parameters
    ----------
    data : pd.DataFrame
        Analysis dataset.

    treatment_col : str
        Binary treatment indicator coded 0/1.

    covariates : list[str]
        Numeric pre-treatment covariates used to estimate
        propensity scores. Categorical variables should
        be dummy-encoded beforehand.

    estimand : {"ATT", "ATE", "OVERLAP"}
        Target estimand / weighting scheme.

        ATT:
            treated weight = 1
            control weight = e(X) / (1 - e(X))

        ATE:
            treated weight = 1 / e(X)
            control weight = 1 / (1 - e(X))

        OVERLAP:
            treated weight = 1 - e(X)
            control weight = e(X)

    group_col : str or None
        Variable used to estimate separate propensity
        score models for each category.

        If None, estimate one model using all observations.

    propensity_col : str
        Name of propensity-score column.

    weight_col : str
        Name of weight column.

    clip : float
        Numerical protection against propensity
        scores exactly equal to 0 or 1.

    Returns
    -------
    weighted_data : pd.DataFrame
        Original data with propensity scores and weights.

    models : dict
        Dictionary of fitted statsmodels GLM models.
        Keys are group values, or "all_data" if
        group_col is None.
    """

    df = data.copy()

    # --------------------------------------------------------
    # 1. Validate columns and settings
    # --------------------------------------------------------

    estimand = estimand.upper()

    if estimand not in {"ATT", "ATE", "OVERLAP"}:
        raise ValueError(
            "estimand must be one of "
            "{'ATT', 'ATE', 'OVERLAP'}."
        )

    if not 0 < clip < 0.5:
        raise ValueError(
            "clip must be between 0 and 0.5."
        )

    required = [treatment_col] + list(covariates)

    if group_col is not None:
        required.append(group_col)

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing columns: {missing}"
        )

    if not df.index.is_unique:
        raise ValueError(
            "DataFrame index must be unique."
        )

    if len(set(covariates)) != len(covariates):
        raise ValueError(
            "Duplicate covariates are not allowed."
        )

    if treatment_col in covariates:
        raise ValueError(
            "treatment_col cannot be in covariates."
        )

    if group_col is not None and group_col in covariates:
        raise ValueError(
            "group_col should not be included in covariates."
        )

    if propensity_col == weight_col:
        raise ValueError(
            "propensity_col and weight_col must differ."
        )

    if propensity_col in required or weight_col in required:
        raise ValueError(
            "Output column names conflict with input columns."
        )

    # --------------------------------------------------------
    # 2. Validate treatment
    # --------------------------------------------------------

    treatment = pd.to_numeric(
        df[treatment_col],
        errors="coerce",
    )

    if treatment.isna().any():
        raise ValueError(
            "Treatment contains missing or non-numeric values."
        )

    treatment_values = set(treatment.unique())

    if not treatment_values.issubset({0, 1}):
        raise ValueError(
            f"{treatment_col!r} must be coded 0/1. "
            f"Observed values: {sorted(treatment_values)}"
        )

    df[treatment_col] = treatment.astype(int)

    # --------------------------------------------------------
    # 3. Prepare groups
    # --------------------------------------------------------

    if group_col is None:

        groups = [("all_data", df)]

    else:

        if df[group_col].isna().any():
            raise ValueError(
                f"{group_col!r} contains missing values."
            )

        groups = list(
            df.groupby(
                group_col,
                sort=False,
                observed=True,
            )
        )

    df[propensity_col] = np.nan
    df[weight_col] = np.nan

    models = {}

    # --------------------------------------------------------
    # 4. Estimate separate models for each group
    # --------------------------------------------------------

    for group_name, group_df in groups:

        print()
        print("=" * 55)
        print(f"Group: {group_name}")
        print(f"Observations: {len(group_df)}")
        print("=" * 55)

        # ----------------------------------------------------
        # 4.1 Prepare X and y
        # ----------------------------------------------------

        X = group_df[covariates].copy()

        for col in covariates:
            X[col] = pd.to_numeric(
                X[col],
                errors="coerce",
            )

        if X.isna().any().any():

            bad_cols = X.columns[
                X.isna().any()
            ].tolist()

            raise ValueError(
                f"Group {group_name}: "
                "Covariates contain missing/non-numeric values. "
                f"Problem columns: {bad_cols}"
            )

        X = X.astype(np.float64)

        if not np.isfinite(X.to_numpy()).all():
            raise ValueError(
                f"Group {group_name}: "
                "Covariates contain infinite values."
            )

        # Remove constant covariates within this group
        constant_cols = [
            col for col in X.columns
            if X[col].nunique() <= 1
        ]

        if constant_cols:

            print(
                "Constant covariates removed:",
                constant_cols
            )

            X = X.drop(columns=constant_cols)

        # Add intercept
        X = sm.add_constant(
            X,
            has_constant="add",
        )

        y = group_df[treatment_col]

        if y.nunique() < 2:
            raise ValueError(
                f"Group {group_name}: "
                "Both treated and control observations "
                "are required."
            )

        # ----------------------------------------------------
        # 4.2 Estimate propensity score
        # ----------------------------------------------------

        model = sm.GLM(
            y,
            X,
            family=sm.families.Binomial(),
        ).fit()

        propensity_score = np.asarray(
            model.predict(X)
        )

        if not np.isfinite(propensity_score).all():
            raise ValueError(
                f"Group {group_name}: "
                "Invalid propensity scores."
            )

        propensity_score = np.clip(
            propensity_score,
            clip,
            1 - clip,
        )

        # ----------------------------------------------------
        # 4.3 Construct weights
        # ----------------------------------------------------

        t = y.to_numpy()
        ps = propensity_score

        if estimand == "ATT":

            weights = np.where(
                t == 1,
                1.0,
                ps / (1 - ps),
            )

        elif estimand == "ATE":

            weights = np.where(
                t == 1,
                1 / ps,
                1 / (1 - ps),
            )

        elif estimand == "OVERLAP":

            weights = np.where(
                t == 1,
                1 - ps,
                ps,
            )

        # ----------------------------------------------------
        # 4.4 Save results
        # ----------------------------------------------------

        df.loc[
            group_df.index,
            propensity_col
        ] = propensity_score

        df.loc[
            group_df.index,
            weight_col
        ] = weights

        models[group_name] = model

        # ----------------------------------------------------
        # 4.5 Basic diagnostics
        # ----------------------------------------------------

        result = pd.DataFrame({
            treatment_col: t,
            propensity_col: ps,
            weight_col: weights,
        })

        treated_ps = result.loc[
            result[treatment_col] == 1,
            propensity_col,
        ]

        control_ps = result.loc[
            result[treatment_col] == 0,
            propensity_col,
        ]

        print(f"Estimand: {estimand}")

        print()
        print("Propensity score:")
        print(
            result.groupby(treatment_col)[propensity_col]
            .describe()[["mean", "std", "min", "max"]]
        )

        print()
        print("Weight:")
        print(
            result.groupby(treatment_col)[weight_col]
            .describe()[["mean", "std", "min", "max"]]
        )

        print()
        print(
            "Observed PS range, treated: "
            f"{treated_ps.min():.4f} - {treated_ps.max():.4f}"
        )

        print(
            "Observed PS range, control: "
            f"{control_ps.min():.4f} - {control_ps.max():.4f}"
        )

        ess = (
            weights.sum() ** 2
            / np.sum(weights ** 2)
        )

        print(f"Effective sample size: {ess:.2f}")

    return df, models


import matplotlib.pyplot as plt


import numpy as np
import matplotlib.pyplot as plt

def plot_propensity_score_distribution(
    data,
    treatment_col="treatment",
    propensity_col="propensity_score",
    weight_col=None,
    bins=30,
    figsize=(8, 5)
):
    treated_mask = data[treatment_col] == 1
    control_mask = data[treatment_col] == 0

    treated = data.loc[treated_mask, propensity_col]
    control = data.loc[control_mask, propensity_col]

    if weight_col is None:
        treated_weights = None
        control_weights = None
    else:
        treated_weights = data.loc[treated_mask, weight_col]
        control_weights = data.loc[control_mask, weight_col]

    fig, ax = plt.subplots(figsize=figsize)

    # Same bin edges for both groups
    edges = np.linspace(0, 1, bins + 1)

    ax.hist(
        control,
        bins=edges,
        weights=control_weights,
        alpha=0.5,
        density=True,
        label="Control"
    )

    ax.hist(
        treated,
        bins=edges,
        weights=treated_weights,
        alpha=0.5,
        density=True,
        label="Treated"
    )

    ax.set_xlabel("Propensity score")
    ax.set_ylabel("Density")
    ax.set_title(
        "Propensity Score Distribution "
        + ("(Unweighted)" if weight_col is None else "(Weighted)")
    )
    ax.legend()

    plt.show()

    return fig


import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_love_plot(
    balance_before,
    balance_after,
    variable_col="Variable",
    smd_col="SMD",
    threshold=0.10,
    figsize=(8, 8),
    variable_map=None
):
    # Combine before- and after-weighting results
    df = balance_before[[variable_col, smd_col]].merge(
        balance_after[[variable_col, smd_col]],
        on=variable_col,
        suffixes=("_before", "_after"),
        validate="one_to_one"
    )

    # Absolute standardized mean differences
    df["before"] = df[f"{smd_col}_before"].abs()
    df["after"] = df[f"{smd_col}_after"].abs()

    # Sort variables by x1, x2, ..., x17
    def variable_order(label):
        match = re.search(
            r"x[_\s]*\{?(\d+)",
            str(label)
        )
        return int(match.group(1)) if match else 999

    df["order"] = df[variable_col].apply(variable_order)

    df = df.sort_values(
        "order", kind="stable"
    ).reset_index(drop=True)

    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=figsize)

    # Connect before and after values
    ax.hlines(
        y=y,
        xmin=df[["before", "after"]].min(axis=1),
        xmax=df[["before", "after"]].max(axis=1),
        color="lightgray",
        linewidth=1.2,
        zorder=1
    )

    # Before weighting
    ax.scatter(
        df["before"],
        y,
        color="#64748B",
        s=25,
        label="Before weighting",
        zorder=3
    )

    # After weighting
    ax.scatter(
        df["after"],
        y,
        color="#168575",
        s=25,
        label="After weighting",
        zorder=3
    )

    # SMD threshold
    ax.axvline(
        threshold,
        color="gray",
        linestyle="--",
        linewidth=1,
        label=f"|SMD| = {threshold:.2f}"
    )

    # Axis settings
    ax.set_yticks(y)
    labels = df[variable_col]

    if variable_map is not None:
        labels = labels.map(variable_map).fillna(labels)

    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_xlabel(
        "Absolute standardized mean difference"
    )
    ax.set_xlim(left=-0.025)

    ax.grid(
        axis="x",
        color="lightgray",
        alpha=0.4
    )
    ax.set_axisbelow(True)

    # Remove unnecessary borders
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    ax.tick_params(axis="y", length=0)

    # Shared legend below the plot
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=3,
        frameon=False,
        fontsize=9
    )

    fig.tight_layout()
    plt.show()

    return fig