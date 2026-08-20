# DiD model
from __future__ import annotations
import time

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



# 1. Lasso (variable selection) 

# 2. DiD estimation (問卷變數會不會改變 TOU tariff 的效果？)
"""Lasso-based variable selection for heterogeneous DID effects.

This module supports three workflows:

1. Pooled DID-Lasso across all cohorts:
       run_lasso_did_one(...)

2. Separate DID-Lasso for each cohort:
       run_lasso_did_by_cohort(...)

3. Three alpha-selection methods:
       alpha_selection="cv"
       alpha_selection="manual"
       alpha_selection="target_count"

The Lasso selects only heterogeneous treatment terms:

    D_it * X_ik

where:

    D_it = treatment_i * post_t

The following terms are always treated as fixed controls and are not
penalized by Lasso:

    entity fixed effects
    time fixed effects
    D_it
    post_t * X_ik

Important
---------
Lasso coefficients are intended for variable selection only. They are
shrunken estimates and should not be reported as final DID effects.
Use a separate post-Lasso DID model for inference.
"""


from dataclasses import dataclass
from typing import Iterable, Literal, Sequence
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.model_selection import GroupKFold


AlphaSelection = Literal["cv", "manual", "target_count"]
AlphaRule = Literal["min", "1se"]
CoefficientScale = Literal["standardized", "original"]


# ============================================================
# General helpers
# ============================================================

def unique_list(seq):
    """Return unique values while preserving their original order."""
    out = []

    for value in seq:
        if value not in out:
            out.append(value)

    return out


def weighted_group_mean(
    frame: pd.DataFrame,
    cols: Sequence[str],
    group_col: str,
    weight_col: str,
) -> pd.DataFrame:
    """Calculate weighted group means for multiple columns."""
    weights = frame[weight_col].astype(float)
    weighted_values = frame[list(cols)].multiply(weights, axis=0)

    numerator = weighted_values.groupby(frame[group_col]).sum()
    denominator = weights.groupby(frame[group_col]).sum()

    return numerator.div(denominator, axis=0)


def residualize_twfe(
    data: pd.DataFrame,
    cols: Sequence[str],
    entity_col: str = "entity_id",
    time_col: str = "month_id",
    weight_col: str = "match_weight",
    keep_cols: Sequence[str] | None = None,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove weighted entity and time fixed effects iteratively.

    Parameters
    ----------
    data:
        Input panel DataFrame.

    cols:
        Numeric columns to residualize.

    entity_col, time_col:
        Entity and time fixed-effect identifiers.

    weight_col:
        Positive observation weights.

    keep_cols:
        Additional columns to preserve in the returned working DataFrame.

    max_iter:
        Maximum number of alternating-demeaning iterations.

    tol:
        Convergence tolerance.

    Returns
    -------
    work:
        Cleaned working DataFrame.

    residualized:
        Residualized versions of `cols`.
    """
    cols = list(cols)

    if keep_cols is None:
        keep_cols = []

    base_cols = unique_list(
        [entity_col, time_col, weight_col] + list(keep_cols) + cols
    )

    work = data[base_cols].copy()
    work = work.dropna(
        subset=cols + [entity_col, time_col, weight_col]
    ).copy()

    if work.empty:
        raise ValueError(
            "No observations remain for TWFE residualization."
        )

    residualized = work[cols].astype(float).copy()
    converged = False
    final_diff = np.nan

    for _ in range(max_iter):
        old_values = residualized.to_numpy(copy=True)

        entity_frame = pd.concat(
            [
                work[[entity_col, weight_col]].reset_index(drop=True),
                residualized.reset_index(drop=True),
            ],
            axis=1,
        )

        entity_means = weighted_group_mean(
            frame=entity_frame,
            cols=cols,
            group_col=entity_col,
            weight_col=weight_col,
        )

        residualized -= entity_means.reindex(
            work[entity_col]
        ).to_numpy()

        time_frame = pd.concat(
            [
                work[[time_col, weight_col]].reset_index(drop=True),
                residualized.reset_index(drop=True),
            ],
            axis=1,
        )

        time_means = weighted_group_mean(
            frame=time_frame,
            cols=cols,
            group_col=time_col,
            weight_col=weight_col,
        )

        residualized -= time_means.reindex(
            work[time_col]
        ).to_numpy()

        final_diff = float(
            np.nanmax(
                np.abs(
                    residualized.to_numpy() - old_values
                )
            )
        )

        if final_diff < tol:
            converged = True
            break

    if not converged:
        warnings.warn(
            "TWFE residualization did not converge within "
            f"{max_iter} iterations. Final difference: {final_diff:.3e}",
            RuntimeWarning,
            stacklevel=2,
        )

    residualized.index = work.index

    return work, residualized


# ============================================================
# Model container
# ============================================================

@dataclass
class LassoDIDModel:
    """Container for a fitted DID-Lasso model."""

    model: Lasso
    alpha: float
    alpha_selection: str
    survey_columns: list[str]
    selected_variables: list[str]
    interaction_columns: list[str]
    control_columns: list[str]
    cv_results: pd.DataFrame
    coefficient_path: pd.DataFrame | None

    # Objects required for coefficient paths and alternative alpha choices.
    x_lasso: np.ndarray
    y_lasso: np.ndarray
    sample_weights: np.ndarray
    x_scale: np.ndarray
    coefficient_tolerance: float


# ============================================================
# Numerical helpers
# ============================================================

def _weighted_mean(
    values: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Return column-wise weighted means."""
    return np.average(values, axis=0, weights=weights)


def _weighted_standardize(
    frame: pd.DataFrame,
    columns: Sequence[str],
    weights: pd.Series,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Standardize columns using weighted means and standard deviations.

    Constant or invalid columns are removed because they cannot be selected
    by Lasso.
    """
    out = frame.copy()
    weight_array = weights.to_numpy(dtype=float)

    scaling: dict[str, dict[str, float]] = {}

    for column in columns:
        values = out[column].to_numpy(dtype=float)

        mean = float(
            np.average(
                values,
                weights=weight_array,
            )
        )

        variance = float(
            np.average(
                (values - mean) ** 2,
                weights=weight_array,
            )
        )

        std = float(np.sqrt(variance))

        if not np.isfinite(std) or std <= 0:
            continue

        out[column] = (values - mean) / std

        scaling[column] = {
            "mean": mean,
            "std": std,
        }

    return out, scaling


def _weighted_partial_out(
    y: np.ndarray,
    z: np.ndarray,
    controls: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove fixed controls from y and each column of z using WLS.

    All inputs should already have entity and time fixed effects removed.
    No intercept is added because the TWFE-residualized variables are
    centered with respect to the fixed effects.
    """
    if controls.shape[1] == 0:
        return y.copy(), z.copy()

    sqrt_weights = np.sqrt(weights)[:, None]
    weighted_controls = controls * sqrt_weights

    weighted_y = y[:, None] * sqrt_weights

    beta_y, *_ = np.linalg.lstsq(
        weighted_controls,
        weighted_y,
        rcond=None,
    )

    y_residual = y - (controls @ beta_y).ravel()

    weighted_z = z * sqrt_weights

    beta_z, *_ = np.linalg.lstsq(
        weighted_controls,
        weighted_z,
        rcond=None,
    )

    z_residual = z - controls @ beta_z

    return y_residual, z_residual


def _make_alpha_grid(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    n_alphas: int = 100,
    alpha_min_ratio: float = 1e-4,
) -> np.ndarray:
    """Create an adaptive descending Lasso alpha grid."""
    if n_alphas < 2:
        raise ValueError("n_alphas must be at least 2.")

    if not 0 < alpha_min_ratio < 1:
        raise ValueError(
            "alpha_min_ratio must be between 0 and 1."
        )

    weighted_xy = x.T @ (weights * y)

    alpha_max = (
        np.max(np.abs(weighted_xy))
        / np.sum(weights)
    )

    if not np.isfinite(alpha_max) or alpha_max <= 0:
        alpha_max = 1.0

    alpha_min = alpha_max * alpha_min_ratio

    return np.geomspace(
        alpha_max,
        alpha_min,
        num=n_alphas,
    )


def _prepare_alpha_grid(
    alphas: Iterable[float] | None,
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    n_alphas: int,
    alpha_min_ratio: float,
) -> np.ndarray:
    """Create or validate a descending alpha grid."""
    if alphas is None:
        return _make_alpha_grid(
            x=x,
            y=y,
            weights=weights,
            n_alphas=n_alphas,
            alpha_min_ratio=alpha_min_ratio,
        )

    alpha_grid = np.asarray(
        list(alphas),
        dtype=float,
    )

    alpha_grid = np.unique(
        alpha_grid[
            np.isfinite(alpha_grid)
            & (alpha_grid > 0)
        ]
    )[::-1]

    if alpha_grid.size == 0:
        raise ValueError(
            "alphas must contain at least one positive finite value."
        )

    return alpha_grid


# ============================================================
# Cross-validation and coefficient paths
# ============================================================

def _cross_validate_lasso(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    groups: np.ndarray,
    alphas: np.ndarray,
    n_splits: int,
    alpha_rule: AlphaRule,
    max_iter: int,
    tol: float,
    random_state: int | None,
) -> tuple[float, pd.DataFrame]:
    """Select alpha using grouped cross-validation and weighted MSE."""
    unique_groups = pd.Series(groups).nunique()
    actual_splits = min(n_splits, unique_groups)

    if actual_splits < 2:
        raise ValueError(
            "At least two unique CV groups are required for grouped "
            "cross-validation."
        )

    splitter = GroupKFold(
        n_splits=actual_splits
    )

    fold_errors = np.full(
        (len(alphas), actual_splits),
        np.nan,
    )

    for fold_id, (train_idx, valid_idx) in enumerate(
        splitter.split(
            x,
            y,
            groups=groups,
        )
    ):
        x_train = x[train_idx]
        y_train = y[train_idx]
        w_train = weights[train_idx]

        x_valid = x[valid_idx]
        y_valid = y[valid_idx]
        w_valid = weights[valid_idx]

        for alpha_id, alpha in enumerate(alphas):
            model = Lasso(
                alpha=float(alpha),
                fit_intercept=False,
                max_iter=max_iter,
                tol=tol,
                selection="cyclic",
                random_state=random_state,
            )

            model.fit(
                x_train,
                y_train,
                sample_weight=w_train,
            )

            prediction = model.predict(x_valid)

            fold_errors[alpha_id, fold_id] = np.average(
                (y_valid - prediction) ** 2,
                weights=w_valid,
            )

    mean_mse = np.nanmean(
        fold_errors,
        axis=1,
    )

    if actual_splits > 1:
        se_mse = (
            np.nanstd(
                fold_errors,
                axis=1,
                ddof=1,
            )
            / np.sqrt(actual_splits)
        )
    else:
        se_mse = np.full_like(
            mean_mse,
            np.nan,
        )

    cv_results = pd.DataFrame(
        {
            "alpha": alphas,
            "mean_cv_mse": mean_mse,
            "se_cv_mse": se_mse,
        }
    )

    minimum_index = int(
        np.nanargmin(mean_mse)
    )

    if alpha_rule == "min":
        selected_alpha = float(
            alphas[minimum_index]
        )

    elif alpha_rule == "1se":
        threshold = (
            mean_mse[minimum_index]
            + se_mse[minimum_index]
        )

        eligible = np.where(
            mean_mse <= threshold
        )[0]

        # The alpha grid is descending. The first eligible alpha is the
        # largest and therefore the most parsimonious penalty.
        selected_alpha = float(
            alphas[eligible[0]]
        )

    else:
        raise ValueError(
            "alpha_rule must be either 'min' or '1se'."
        )

    cv_results["selected"] = np.isclose(
        cv_results["alpha"],
        selected_alpha,
    )

    return selected_alpha, cv_results


def _calculate_coefficient_path(
    x_lasso: np.ndarray,
    y_lasso: np.ndarray,
    weights: np.ndarray,
    x_scale: np.ndarray,
    variables: Sequence[str],
    alphas: np.ndarray,
    coefficient_tolerance: float,
    max_iter: int,
    tol: float,
    random_state: int | None,
) -> pd.DataFrame:
    """Calculate standardized and original-scale coefficient paths."""
    rows = []

    start_time = time.time()
    total = len(alphas)

    for i, alpha in enumerate(alphas, start=1):

        elapsed = time.time() - start_time

        if i > 1:
            avg_time = elapsed / (i - 1)
            remaining = avg_time * (total - i + 1)

            print(
                f"[Lasso {i}/{total}] "
                f"alpha={alpha:.6g} | "
                f"elapsed={elapsed/60:.1f} min | "
                f"ETA={remaining/60:.1f} min"
            )
        else:
            print(
                f"[Lasso {i}/{total}] "
                f"alpha={alpha:.6g}"
            )

        model = Lasso(
            alpha=float(alpha),
            fit_intercept=False,
            max_iter=max_iter,
            tol=tol,
            selection="cyclic",
            random_state=random_state,
        )

        model.fit(
            x_lasso,
            y_lasso,
            sample_weight=weights,
        )

        standardized_coefficients = model.coef_.copy()

        original_coefficients = (
            standardized_coefficients / x_scale
        )

        n_selected = int(
            np.sum(
                np.abs(original_coefficients)
                > coefficient_tolerance
            )
        )

        print(
            f"    → selected {n_selected} variables"
        )

        row = {
            "alpha": float(alpha),
            "n_selected": n_selected,
        }

        for variable, standardized_coef, original_coef in zip(
            variables,
            standardized_coefficients,
            original_coefficients,
        ):
            row[f"standardized::{variable}"] = float(
                standardized_coef
            )
            row[f"original::{variable}"] = float(
                original_coef
            )

        rows.append(row)

    return pd.DataFrame(rows)


def _select_alpha_from_target_count(
    path_df: pd.DataFrame,
    target_n_selected: int,
) -> float:
    """Select the strongest alpha that keeps up to the target count."""
    if target_n_selected < 1:
        raise ValueError(
            "target_n_selected must be at least 1."
        )

    eligible = path_df.loc[
        (path_df["n_selected"] > 0)
        & (
            path_df["n_selected"]
            <= target_n_selected
        )
    ].copy()

    if eligible.empty:
        available_counts = sorted(
            path_df["n_selected"]
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )

        raise ValueError(
            "No alpha in the current grid selects between 1 and "
            f"{target_n_selected} variables. Available counts: "
            f"{available_counts}. Use a wider or denser alpha grid."
        )

    # First get as close as possible to the target without exceeding it.
    best_count = int(
        eligible["n_selected"].max()
    )

    candidates = eligible.loc[
        eligible["n_selected"] == best_count
    ]

    # If multiple alpha values produce the same count, use the strongest
    # penalty, meaning the largest alpha.
    selected_alpha = float(
        candidates["alpha"].max()
    )

    return selected_alpha


# ============================================================
# Main DID-Lasso estimator
# ============================================================

def fit_lasso_did(
    df: pd.DataFrame,
    outcome_col: str,
    survey_columns: Sequence[str],
    entity_col: str = "entity_id",
    time_col: str = "month_id",
    weight_col: str = "match_weight",
    cv_group_col: str = "aID",
    post_col: str = "post",
    treatment_post_col: str = "D",
    always_keep_columns: Sequence[str] | None = None,
    standardize_survey: bool = True,
    alpha_selection: AlphaSelection = "cv",
    alpha_rule: AlphaRule = "1se",
    manual_alpha: float | None = None,
    target_n_selected: int | None = None,
    n_splits: int = 5,
    alphas: Iterable[float] | None = None,
    n_alphas: int = 100,
    alpha_min_ratio: float = 1e-4,
    coefficient_tolerance: float = 1e-8,
    max_iter: int = 100_000,
    tol: float = 1e-7,
    random_state: int | None = 123,
    print_summary: bool = True,
) -> tuple[LassoDIDModel, pd.DataFrame, dict]:
    """Select heterogeneous DID effects using grouped Lasso.

    Parameters
    ----------
    df:
        Long-format panel DataFrame.

    outcome_col:
        Numeric outcome variable.

    survey_columns:
        Numeric survey variables to test as treatment-effect moderators.

    entity_col, time_col:
        Entity and time fixed-effect identifiers.

    weight_col:
        Positive observation-weight column.

    cv_group_col:
        Group used by GroupKFold. All observations from the same group
        remain in the same fold.

    post_col:
        Post-period indicator.

    treatment_post_col:
        DID treatment variable, normally treatment * post.

    standardize_survey:
        Whether to standardize survey variables before creating
        interactions.

    alpha_selection:
        Alpha-selection method:

        - "cv": grouped cross-validation.
        - "manual": use `manual_alpha`.
        - "target_count": automatically choose alpha to retain as many
          variables as possible without exceeding `target_n_selected`.

    alpha_rule:
        Used only when `alpha_selection="cv"`:

        - "min": alpha with minimum CV error.
        - "1se": largest alpha within one standard error of the minimum.

    manual_alpha:
        Positive alpha used when `alpha_selection="manual"`.

    target_n_selected:
        Maximum number of non-zero coefficients when
        `alpha_selection="target_count"`.

    alphas:
        Optional custom alpha grid for CV or target-count selection.

    n_alphas:
        Number of automatically generated alpha values.

    alpha_min_ratio:
        Minimum alpha divided by maximum alpha.

    coefficient_tolerance:
        Absolute coefficient threshold used to classify coefficients as
        non-zero.

    Returns
    -------
    fitted_model:
        Fitted LassoDIDModel.

    selection_df:
        One row per candidate survey variable.

    diagnostics:
        Sample sizes, alpha information, scaling information, and other
        diagnostics.
    """
    survey_columns = unique_list(
        list(survey_columns)
    )
    if always_keep_columns is None:
        always_keep_columns = []

    always_keep_columns = unique_list(
        list(always_keep_columns)
    )

    # 確保 always_keep 都有包含在 survey_columns
    missing_keep = [
        col for col in always_keep_columns
        if col not in survey_columns
    ]

    if missing_keep:
        raise ValueError(
            f"always_keep_columns not found in survey_columns: {missing_keep}"
        )

    if not survey_columns:
        raise ValueError(
            "survey_columns cannot be empty."
        )

    if alpha_selection not in {
        "cv",
        "manual",
        "target_count",
    }:
        raise ValueError(
            "alpha_selection must be 'cv', 'manual', or "
            "'target_count'."
        )

    required_cols = unique_list(
        [
            outcome_col,
            post_col,
            treatment_post_col,
            entity_col,
            time_col,
            weight_col,
            cv_group_col,
        ]
        + survey_columns
    )

    missing_cols = [
        column
        for column in required_cols
        if column not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}"
        )

    data = df[required_cols].copy()

    numeric_cols = [
        outcome_col,
        post_col,
        treatment_post_col,
        weight_col,
    ] + survey_columns

    for column in numeric_cols:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    data = data.dropna(
        subset=required_cols
    ).copy()

    data = data.loc[
        data[weight_col] > 0
    ].copy()

    if data.empty:
        raise ValueError(
            "No complete positive-weight observations remain after "
            "data cleaning."
        )

    valid_survey_columns = [
        column
        for column in survey_columns
        if data[column].nunique(dropna=True) > 1
    ]

    dropped_constant_columns = [
        column
        for column in survey_columns
        if column not in valid_survey_columns
    ]

    if not valid_survey_columns:
        raise ValueError(
            "All survey variables are constant in the current sample."
        )

    scaling: dict[str, dict[str, float]] = {}

    if standardize_survey:
        data, scaling = _weighted_standardize(
            frame=data,
            columns=valid_survey_columns,
            weights=data[weight_col],
        )

        valid_survey_columns = list(
            scaling
        )

    if not valid_survey_columns:
        raise ValueError(
            "No valid survey variables remain after standardization."
        )

    post_interactions = []
    treatment_interactions = []
    interaction_to_variable = {}

    for column in valid_survey_columns:
        post_name = (
            f"{post_col}_x_{column}"
        )

        treatment_name = (
            f"{treatment_post_col}_x_{column}"
        )

        data[post_name] = (
            data[post_col]
            * data[column]
        )

        data[treatment_name] = (
            data[treatment_post_col]
            * data[column]
        )

        post_interactions.append(
            post_name
        )

        treatment_interactions.append(
            treatment_name
        )

        interaction_to_variable[
            treatment_name
        ] = column

    always_keep_interactions = [
        f"{treatment_post_col}_x_{col}"
        for col in always_keep_columns
        if col in valid_survey_columns
    ]

    lasso_interactions = [
        name for name in treatment_interactions
        if name not in always_keep_interactions
    ]

    residualize_columns = unique_list(
        [
            outcome_col,
            treatment_post_col,
        ]
        + post_interactions
        + treatment_interactions
    )

    work, residualized = residualize_twfe(
        data=data,
        cols=residualize_columns,
        entity_col=entity_col,
        time_col=time_col,
        weight_col=weight_col,
        keep_cols=[cv_group_col],
    )

    controls = residualized[
        [treatment_post_col]
        + post_interactions
        + always_keep_interactions
    ].to_numpy(dtype=float)

    treatment_interactions = lasso_interactions

    candidate_x = residualized[
        lasso_interactions
    ].to_numpy(dtype=float)

    y = residualized[
        outcome_col
    ].to_numpy(dtype=float)

    weights = work[
        weight_col
    ].to_numpy(dtype=float)

    groups = work[
        cv_group_col
    ].to_numpy()


    y_partial, x_partial = _weighted_partial_out(
        y=y,
        z=candidate_x,
        controls=controls,
        weights=weights,
    )

    residual_variance = np.average(
        (
            x_partial
            - _weighted_mean(
                x_partial,
                weights,
            )
        ) ** 2,
        axis=0,
        weights=weights,
    )

    valid_mask = (
        np.isfinite(residual_variance)
        & (residual_variance > 1e-14)
    )

    removed_collinear_interactions = [
        interaction_to_variable[name]
        for name, keep in zip(
            treatment_interactions,
            valid_mask,
        )
        if not keep
    ]

    treatment_interactions = [
        name
        for name, keep in zip(
            treatment_interactions,
            valid_mask,
        )
        if keep
    ]

    x_partial = x_partial[
        :,
        valid_mask,
    ]

    if x_partial.shape[1] == 0:
        raise ValueError(
            "No D x X interactions retain variation after fixed effects "
            "and fixed controls are removed."
        )

    candidate_variables = [
        interaction_to_variable[name]
        for name in treatment_interactions
    ]

    x_mean = _weighted_mean(
        x_partial,
        weights,
    )

    x_centered = (
        x_partial - x_mean
    )

    x_scale = np.sqrt(
        np.average(
            x_centered ** 2,
            axis=0,
            weights=weights,
        )
    )

    if (
        np.any(~np.isfinite(x_scale))
        or np.any(x_scale <= 0)
    ):
        raise ValueError(
            "Invalid candidate scaling values were produced."
        )

    x_lasso = (
        x_centered / x_scale
    )

    y_mean = float(
        np.average(
            y_partial,
            weights=weights,
        )
    )

    y_lasso = (
        y_partial - y_mean
    )

    alpha_grid = _prepare_alpha_grid(
        alphas=alphas,
        x=x_lasso,
        y=y_lasso,
        weights=weights,
        n_alphas=n_alphas,
        alpha_min_ratio=alpha_min_ratio,
    )

    cv_results = pd.DataFrame()
    coefficient_path = None

    if alpha_selection == "cv":
        selected_alpha, cv_results = _cross_validate_lasso(
            x=x_lasso,
            y=y_lasso,
            weights=weights,
            groups=groups,
            alphas=alpha_grid,
            n_splits=n_splits,
            alpha_rule=alpha_rule,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
        )

    elif alpha_selection == "manual":
        if (
            manual_alpha is None
            or not np.isfinite(manual_alpha)
            or manual_alpha <= 0
        ):
            raise ValueError(
                "manual_alpha must be a positive finite value when "
                "alpha_selection='manual'."
            )

        selected_alpha = float(
            manual_alpha
        )

    else:
        if target_n_selected is None:
            raise ValueError(
                "target_n_selected is required when "
                "alpha_selection='target_count'."
            )

        if target_n_selected > len(
            candidate_variables
        ):
            raise ValueError(
                "target_n_selected cannot exceed the number of valid "
                f"candidate variables ({len(candidate_variables)})."
            )

        coefficient_path = _calculate_coefficient_path(
            x_lasso=x_lasso,
            y_lasso=y_lasso,
            weights=weights,
            x_scale=x_scale,
            variables=candidate_variables,
            alphas=alpha_grid,
            coefficient_tolerance=coefficient_tolerance,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
        )

        selected_alpha = _select_alpha_from_target_count(
            path_df=coefficient_path,
            target_n_selected=target_n_selected,
        )

    final_model = Lasso(
        alpha=selected_alpha,
        fit_intercept=False,
        max_iter=max_iter,
        tol=tol,
        selection="cyclic",
        random_state=random_state,
    )

    final_model.fit(
        x_lasso,
        y_lasso,
        sample_weight=weights,
    )

    standardized_coefficients = (
        final_model.coef_.copy()
    )

    coefficients = (
        standardized_coefficients
        / x_scale
    )

    selected = (
        np.abs(coefficients)
        > coefficient_tolerance
    )

    selected_variables = [
        variable
        for variable, keep in zip(
            candidate_variables,
            selected,
        )
        if keep
    ]

    selection_df = pd.DataFrame(
        {
            "survey_variable": candidate_variables,
            "interaction": treatment_interactions,
            "standardized_lasso_coef": standardized_coefficients,
            "lasso_coef": coefficients,
            "abs_lasso_coef": np.abs(coefficients),
            "selected": selected,
        }
    )

    selection_df = selection_df.sort_values(
        [
            "selected",
            "abs_lasso_coef",
        ],
        ascending=[
            False,
            False,
        ],
    ).reset_index(drop=True)

    fitted_model = LassoDIDModel(
        model=final_model,
        alpha=selected_alpha,
        alpha_selection=alpha_selection,
        survey_columns=candidate_variables,
        selected_variables=selected_variables,
        interaction_columns=treatment_interactions,
        control_columns=(
            [treatment_post_col]
            + post_interactions
            + always_keep_interactions
        ),
        cv_results=cv_results,
        coefficient_path=coefficient_path,
        x_lasso=x_lasso,
        y_lasso=y_lasso,
        sample_weights=weights,
        x_scale=x_scale,
        coefficient_tolerance=coefficient_tolerance,
    )

    diagnostics = {
        "alpha": selected_alpha,
        "alpha_selection": alpha_selection,
        "alpha_rule": (
            alpha_rule
            if alpha_selection == "cv"
            else None
        ),
        "manual_alpha": (
            manual_alpha
            if alpha_selection == "manual"
            else None
        ),
        "target_n_selected": (
            target_n_selected
            if alpha_selection == "target_count"
            else None
        ),
        "n_obs": len(work),
        "n_entities": work[entity_col].nunique(),
        "n_cv_groups": work[cv_group_col].nunique(),
        "n_candidates": len(candidate_variables),
        "n_selected": len(selected_variables),
        "selected_variables": selected_variables,
        "dropped_constant_columns": dropped_constant_columns,
        "removed_collinear_interactions": (
            removed_collinear_interactions
        ),
        "survey_scaling": scaling,
        "cv_results": cv_results,
        "coefficient_path": coefficient_path,
    }

    if print_summary:
        print("\nDID Lasso")
        print("=========")
        print(f"Outcome: {outcome_col}")
        print(f"Observations: {len(work)}")
        print(
            f"CV groups: "
            f"{work[cv_group_col].nunique()}"
        )
        print(
            f"Alpha selection: {alpha_selection}"
        )

        if alpha_selection == "cv":
            print(
                f"Alpha rule: {alpha_rule}"
            )

        if alpha_selection == "target_count":
            print(
                "Requested maximum number of selected variables: "
                f"{target_n_selected}"
            )

        print(
            f"Selected alpha: {selected_alpha:.6g}"
        )

        print(
            "Selected interactions: "
            f"{len(selected_variables)} / "
            f"{len(candidate_variables)}"
        )

        if selected_variables:
            print("Selected survey variables:")

            for variable in selected_variables:
                print(f"  - {variable}")

        else:
            print(
                "No survey variables were selected."
            )

    return (
        fitted_model,
        selection_df,
        diagnostics,
    )


# ============================================================
# Pooled and cohort wrappers
# ============================================================

def run_lasso_did_one(
    df: pd.DataFrame,
    outcome_col: str,
    survey_columns: Sequence[str],
    **kwargs,
) -> tuple[
    LassoDIDModel,
    pd.DataFrame,
    dict,
]:
    """Run one pooled DID-Lasso model on the supplied panel."""
    return fit_lasso_did(
        df=df,
        outcome_col=outcome_col,
        survey_columns=survey_columns,
        **kwargs,
    )


def run_lasso_did_by_cohort(
    df: pd.DataFrame,
    outcome_col: str,
    survey_columns: Sequence[str],
    cohorts: Sequence[str] | None = None,
    cohort_col: str = "cohort_id",
    treatment_col: str = "treatment",
    treated_id_col: str = "aID",
    min_treated: int = 30,
    print_summary: bool = True,
    raise_on_error: bool = False,
    **kwargs,
) -> tuple[
    dict[str, LassoDIDModel],
    pd.DataFrame,
    dict[str, dict],
]:
    """Run DID-Lasso separately for each cohort."""
    required = [
        cohort_col,
        treatment_col,
        treated_id_col,
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required cohort columns: {missing}"
        )

    if cohorts is None:
        cohorts = sorted(
            df[cohort_col]
            .dropna()
            .unique()
        )

    cohort_models: dict[
        str,
        LassoDIDModel,
    ] = {}

    cohort_diagnostics: dict[
        str,
        dict,
    ] = {}

    all_results = []

    for cohort in cohorts:
        cohort_df = df.loc[
            df[cohort_col] == cohort
        ].copy()

        n_treated = cohort_df.loc[
            cohort_df[treatment_col] == 1,
            treated_id_col,
        ].nunique()

        if n_treated < min_treated:
            print(
                f"Skipping cohort {cohort}: only "
                f"{n_treated} treated households"
            )
            continue

        print(
            f"Running Lasso for cohort {cohort}, "
            f"treated households = {n_treated}"
        )

        try:
            fitted_model, selection_df, diagnostics = (
                fit_lasso_did(
                    df=cohort_df,
                    outcome_col=outcome_col,
                    survey_columns=survey_columns,
                    print_summary=print_summary,
                    **kwargs,
                )
            )

            selection_df[
                cohort_col
            ] = cohort

            selection_df[
                "outcome"
            ] = outcome_col

            selection_df[
                "n_treated"
            ] = n_treated

            selection_df[
                "alpha"
            ] = diagnostics["alpha"]

            selection_df[
                "alpha_selection"
            ] = diagnostics[
                "alpha_selection"
            ]

            selection_df[
                "n_obs"
            ] = diagnostics["n_obs"]

            preferred_cols = [
                cohort_col,
                "outcome",
                "survey_variable",
                "interaction",
                "standardized_lasso_coef",
                "lasso_coef",
                "abs_lasso_coef",
                "selected",
                "alpha",
                "alpha_selection",
                "n_treated",
                "n_obs",
            ]

            selection_df = selection_df[
                preferred_cols
            ]

            cohort_key = str(cohort)

            cohort_models[
                cohort_key
            ] = fitted_model

            cohort_diagnostics[
                cohort_key
            ] = diagnostics

            all_results.append(
                selection_df
            )

        except Exception as error:
            if raise_on_error:
                raise

            print(
                f"Failed cohort {cohort}: {error}"
            )

    if not all_results:
        return (
            cohort_models,
            pd.DataFrame(),
            cohort_diagnostics,
        )

    cohort_results_df = pd.concat(
        all_results,
        ignore_index=True,
    )

    return (
        cohort_models,
        cohort_results_df,
        cohort_diagnostics,
    )


# ============================================================
# Public path and alpha-selection helpers
# ============================================================

def get_lasso_coefficient_path(
    fitted_model: LassoDIDModel,
    alphas: Iterable[float] | None = None,
    n_alphas: int = 100,
    alpha_min_ratio: float = 1e-4,
    coefficient_tolerance: float | None = None,
    max_iter: int = 100_000,
    tol: float = 1e-7,
    random_state: int | None = 123,
) -> pd.DataFrame:
    """Return the coefficient path for a fitted DID-Lasso design."""
    if coefficient_tolerance is None:
        coefficient_tolerance = (
            fitted_model.coefficient_tolerance
        )

    alpha_grid = _prepare_alpha_grid(
        alphas=alphas,
        x=fitted_model.x_lasso,
        y=fitted_model.y_lasso,
        weights=fitted_model.sample_weights,
        n_alphas=n_alphas,
        alpha_min_ratio=alpha_min_ratio,
    )

    return _calculate_coefficient_path(
        x_lasso=fitted_model.x_lasso,
        y_lasso=fitted_model.y_lasso,
        weights=fitted_model.sample_weights,
        x_scale=fitted_model.x_scale,
        variables=fitted_model.survey_columns,
        alphas=alpha_grid,
        coefficient_tolerance=coefficient_tolerance,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
    )


def select_alpha_by_n_variables(
    fitted_model: LassoDIDModel,
    target_n_selected: int,
    alphas: Iterable[float] | None = None,
    n_alphas: int = 300,
    alpha_min_ratio: float = 1e-6,
    coefficient_tolerance: float | None = None,
) -> tuple[float, pd.DataFrame]:
    """Select alpha to retain up to a requested number of variables."""
    if target_n_selected > len(
        fitted_model.survey_columns
    ):
        raise ValueError(
            "target_n_selected cannot exceed the number of valid "
            f"candidate variables ({len(fitted_model.survey_columns)})."
        )

    if (
        alphas is None
        and fitted_model.coefficient_path is not None
    ):
        path_df = fitted_model.coefficient_path.copy()
    else:
        path_df = get_lasso_coefficient_path(
            fitted_model=fitted_model,
            alphas=alphas,
            n_alphas=n_alphas,
            alpha_min_ratio=alpha_min_ratio,
            coefficient_tolerance=coefficient_tolerance,
        )

    selected_alpha = _select_alpha_from_target_count(
        path_df=path_df,
        target_n_selected=target_n_selected,
    )

    return selected_alpha, path_df


# ============================================================
# Plotting
# ============================================================

def plot_lasso_cv(
    fitted_model: LassoDIDModel,
    title: str | None = None,
    figsize: tuple[float, float] = (7, 5),
):
    """Plot grouped cross-validation error across alpha values."""
    cv_df = fitted_model.cv_results.copy()

    if (
        cv_df.empty
        or "mean_cv_mse" not in cv_df.columns
        or cv_df["mean_cv_mse"].isna().all()
    ):
        raise ValueError(
            "No cross-validation results are available. "
            "Fit the model with alpha_selection='cv'."
        )

    fig, ax = plt.subplots(
        figsize=figsize
    )

    ax.plot(
        cv_df["alpha"],
        cv_df["mean_cv_mse"],
        marker="o",
        markersize=3,
    )

    ax.fill_between(
        cv_df["alpha"],
        (
            cv_df["mean_cv_mse"]
            - cv_df["se_cv_mse"]
        ),
        (
            cv_df["mean_cv_mse"]
            + cv_df["se_cv_mse"]
        ),
        alpha=0.2,
    )

    ax.axvline(
        fitted_model.alpha,
        linestyle="--",
        label=(
            "Selected alpha = "
            f"{fitted_model.alpha:.4g}"
        ),
    )

    ax.set_xscale("log")
    ax.invert_xaxis()

    ax.set_xlabel("Lasso alpha")
    ax.set_ylabel(
        "Cross-validation MSE"
    )

    if title is None:
        title = (
            "Lasso Cross-Validation Curve"
        )

    ax.set_title(title)
    ax.legend()

    fig.tight_layout()
    plt.show()

    return fig, ax


def plot_lasso_coefficient_path(
    fitted_model: LassoDIDModel,
    alphas: Iterable[float] | None = None,
    n_alphas: int = 100,
    alpha_min_ratio: float = 1e-4,
    coefficient_scale: CoefficientScale = "standardized",
    coefficient_tolerance: float | None = None,
    show_selected_alpha: bool = True,
    show_legend: bool | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (8, 6),
):
    """Plot Lasso coefficient paths across alpha values.

    Parameters
    ----------
    coefficient_scale:
        - "standardized": coefficients used directly by Lasso.
        - "original": coefficients converted back from candidate scaling.
    """
    if coefficient_scale not in {
        "standardized",
        "original",
    }:
        raise ValueError(
            "coefficient_scale must be 'standardized' or 'original'."
        )

    if (
        alphas is None
        and fitted_model.coefficient_path is not None
    ):
        # 直接使用前面 target_count 已經算好的 path
        path_df = fitted_model.coefficient_path.copy()

    else:
        # 沒有現成 path 才重新計算
        path_df = get_lasso_coefficient_path(
            fitted_model=fitted_model,
            alphas=alphas,
            n_alphas=n_alphas,
            alpha_min_ratio=alpha_min_ratio,
            coefficient_tolerance=coefficient_tolerance,
        )

    prefix = (
        f"{coefficient_scale}::"
    )

    coefficient_columns = [
        column
        for column in path_df.columns
        if column.startswith(prefix)
    ]

    fig, ax = plt.subplots(
        figsize=figsize
    )

    for column in coefficient_columns:
        variable = column.split(
            "::",
            maxsplit=1,
        )[1]

        ax.plot(
            path_df["alpha"],
            path_df[column],
            label=variable,
        )

    ax.axhline(
        0,
        linewidth=1,
    )

    if show_selected_alpha:
        ax.axvline(
            fitted_model.alpha,
            linestyle="--",
            label=(
                "Selected alpha = "
                f"{fitted_model.alpha:.4g}"
            ),
        )

    ax.set_xscale("log")
    # ax.invert_xaxis()

    ax.set_xlabel("Lasso alpha")

    if coefficient_scale == "standardized":
        ax.set_ylabel(
            "Standardized Lasso coefficient"
        )
    else:
        ax.set_ylabel(
            "Lasso coefficient"
        )

    if title is None:
        title = (
            "Lasso Coefficient Paths"
        )

    ax.set_title(title)

    if show_legend is None:
        show_legend = (
            len(coefficient_columns) <= 15
        )

    if show_legend:
        ax.legend(
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
        )

    fig.tight_layout()
    plt.show()

    return fig, ax, path_df


# ============================================================
# Cohort result summaries
# ============================================================

def summarize_lasso_selection(
    cohort_results_df: pd.DataFrame,
    cohort_col: str = "cohort_id",
) -> pd.DataFrame:
    """Summarize how often each variable is selected across cohorts."""
    required = {
        cohort_col,
        "survey_variable",
        "selected",
    }

    missing = (
        required
        - set(cohort_results_df.columns)
    )

    if missing:
        raise ValueError(
            "cohort_results_df is missing required columns: "
            f"{sorted(missing)}"
        )

    total_cohorts = (
        cohort_results_df[cohort_col]
        .nunique()
    )

    summary = (
        cohort_results_df
        .groupby(
            "survey_variable",
            as_index=False,
        )
        .agg(
            n_cohorts_available=(
                cohort_col,
                "nunique",
            ),
            n_cohorts_selected=(
                "selected",
                "sum",
            ),
            mean_lasso_coef=(
                "lasso_coef",
                "mean",
            ),
            mean_abs_lasso_coef=(
                "abs_lasso_coef",
                "mean",
            ),
        )
    )

    summary[
        "selection_rate_available"
    ] = (
        summary["n_cohorts_selected"]
        / summary["n_cohorts_available"]
    )

    summary[
        "selection_rate_all"
    ] = (
        summary["n_cohorts_selected"]
        / total_cohorts
    )

    return summary.sort_values(
        [
            "n_cohorts_selected",
            "mean_abs_lasso_coef",
        ],
        ascending=[
            False,
            False,
        ],
    ).reset_index(drop=True)