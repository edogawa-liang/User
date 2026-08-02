# DiD model

# 1. Lasso (variable selection) 

# 2. DiD estimation (問卷變數會不會改變 TOU tariff 的效果？)

"""Lasso-based variable selection for heterogeneous DID effects.

This module is designed to work with the matched panel produced by
``did_utils.build_matched_panel``. It reuses ``residualize_twfe`` from
``did_utils`` and lets Lasso select only the heterogeneous treatment terms

    D_it * X_ik

where ``D_it = treatment_i * post_t``.

The following terms are treated as fixed controls and are not selected by
Lasso:

    entity fixed effects
    time fixed effects
    D_it
    post_t * X_ik

The Lasso coefficients are intended for variable selection only. They are
shrunken estimates and should not be reported as final DID effects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.model_selection import GroupKFold


def unique_list(seq):
    out = []
    for x in seq:
        if x not in out:
            out.append(x)
    return out

def weighted_group_mean(frame, cols, group_col, weight_col):
    w = frame[weight_col].astype(float)
    tmp = frame[cols].multiply(w, axis=0)

    numerator = tmp.groupby(frame[group_col]).sum()
    denominator = w.groupby(frame[group_col]).sum()

    return numerator.div(denominator, axis=0)

def residualize_twfe(
    data,
    cols,
    entity_col="entity_id",
    time_col="month_id",
    weight_col="match_weight",
    keep_cols=None,
    max_iter=100,
    tol=1e-10
):
    if keep_cols is None:
        keep_cols = []

    base_cols = unique_list([entity_col, time_col, weight_col] + keep_cols + cols)

    work = data[base_cols].copy()
    work = work.dropna(subset=cols + [entity_col, time_col, weight_col])

    R = work[cols].astype(float).copy()

    for _ in range(max_iter):
        old_values = R.values.copy()

        temp = pd.concat(
            [work[[entity_col, weight_col]].reset_index(drop=True), R.reset_index(drop=True)],
            axis=1
        )

        entity_means = weighted_group_mean(temp, cols, entity_col, weight_col)
        R -= entity_means.reindex(work[entity_col]).to_numpy()

        temp = pd.concat(
            [work[[time_col, weight_col]].reset_index(drop=True), R.reset_index(drop=True)],
            axis=1
        )

        time_means = weighted_group_mean(temp, cols, time_col, weight_col)
        R -= time_means.reindex(work[time_col]).to_numpy()

        diff = np.nanmax(np.abs(R.values - old_values))

        if diff < tol:
            break

    R.index = work.index

    return work, R

# ----------------------------------------------------------------

@dataclass
class LassoDIDModel:
    """Container for a fitted DID-Lasso model."""

    model: Lasso
    alpha: float
    survey_columns: list[str]
    selected_variables: list[str]
    interaction_columns: list[str]
    control_columns: list[str]
    cv_results: pd.DataFrame


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return column-wise weighted means."""
    return np.average(values, axis=0, weights=weights)


def _weighted_standardize(
    frame: pd.DataFrame,
    columns: Sequence[str],
    weights: pd.Series,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Standardize columns using weighted means and standard deviations.

    Constant columns are removed because they cannot be selected by Lasso.
    """
    out = frame.copy()
    w = weights.to_numpy(dtype=float)
    scaling = {}

    valid_columns = []

    for column in columns:
        values = out[column].to_numpy(dtype=float)
        mean = float(np.average(values, weights=w))
        variance = float(np.average((values - mean) ** 2, weights=w))
        std = float(np.sqrt(variance))

        if not np.isfinite(std) or std <= 0:
            continue

        out[column] = (values - mean) / std
        scaling[column] = {"mean": mean, "std": std}
        valid_columns.append(column)

    return out, scaling


def _weighted_partial_out(
    y: np.ndarray,
    z: np.ndarray,
    controls: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove fixed controls from y and every column of z using WLS.

    All inputs should already have entity and time fixed effects removed.
    No intercept is added because the TWFE-residualized variables are centered
    with respect to the fixed effects.
    """
    if controls.shape[1] == 0:
        return y.copy(), z.copy()

    sqrt_w = np.sqrt(weights)[:, None]
    weighted_controls = controls * sqrt_w

    weighted_y = y[:, None] * sqrt_w
    beta_y, *_ = np.linalg.lstsq(weighted_controls, weighted_y, rcond=None)
    y_resid = y - (controls @ beta_y).ravel()

    weighted_z = z * sqrt_w
    beta_z, *_ = np.linalg.lstsq(weighted_controls, weighted_z, rcond=None)
    z_resid = z - controls @ beta_z

    return y_resid, z_resid


def _make_alpha_grid(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    n_alphas: int = 100,
    alpha_min_ratio: float = 1e-4,
) -> np.ndarray:
    """Create an adaptive descending Lasso alpha grid."""
    weighted_xy = x.T @ (weights * y)
    alpha_max = np.max(np.abs(weighted_xy)) / np.sum(weights)

    if not np.isfinite(alpha_max) or alpha_max <= 0:
        alpha_max = 1.0

    alpha_min = alpha_max * alpha_min_ratio
    return np.geomspace(alpha_max, alpha_min, num=n_alphas)


def _cross_validate_lasso(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    groups: np.ndarray,
    alphas: np.ndarray,
    n_splits: int,
    alpha_rule: str,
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

    splitter = GroupKFold(n_splits=actual_splits)
    fold_errors = np.full((len(alphas), actual_splits), np.nan)

    for fold_id, (train_idx, valid_idx) in enumerate(
        splitter.split(x, y, groups=groups)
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
            model.fit(x_train, y_train, sample_weight=w_train)
            prediction = model.predict(x_valid)

            fold_errors[alpha_id, fold_id] = np.average(
                (y_valid - prediction) ** 2,
                weights=w_valid,
            )

    mean_mse = np.nanmean(fold_errors, axis=1)
    se_mse = np.nanstd(fold_errors, axis=1, ddof=1) / np.sqrt(actual_splits)

    cv_results = pd.DataFrame(
        {
            "alpha": alphas,
            "mean_cv_mse": mean_mse,
            "se_cv_mse": se_mse,
        }
    )

    minimum_index = int(np.nanargmin(mean_mse))

    if alpha_rule == "min":
        selected_alpha = float(alphas[minimum_index])
    elif alpha_rule == "1se":
        threshold = mean_mse[minimum_index] + se_mse[minimum_index]
        eligible = np.where(mean_mse <= threshold)[0]

        # The alpha grid is descending, so the first eligible value is the
        # largest and therefore the most parsimonious penalty.
        selected_alpha = float(alphas[eligible[0]])
    else:
        raise ValueError("alpha_rule must be either 'min' or '1se'.")

    cv_results["selected"] = np.isclose(
        cv_results["alpha"], selected_alpha
    )

    return selected_alpha, cv_results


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
    standardize_survey: bool = True,
    n_splits: int = 5,
    alphas: Iterable[float] | None = None,
    n_alphas: int = 100,
    alpha_min_ratio: float = 1e-4,
    alpha_rule: str = "1se",
    coefficient_tolerance: float = 1e-8,
    max_iter: int = 100_000,
    tol: float = 1e-7,
    random_state: int | None = 123,
    print_summary: bool = True,
) -> tuple[LassoDIDModel, pd.DataFrame, dict]:
    """Select heterogeneous DID effects using grouped cross-validated Lasso.

    Parameters
    ----------
    df:
        Panel DataFrame containing the outcome, D, post, survey variables,
        fixed-effect identifiers, weights, and cross-validation groups.
    outcome_col:
        Outcome variable.
    survey_columns:
        Numeric survey variables to test as treatment-effect moderators.
    entity_col, time_col:
        Entity and time fixed-effect columns.
    weight_col:
        Observation weight column.
    cv_group_col:
        Group used by GroupKFold. All observations for the same group remain
        in the same fold.
    post_col:
        Post-period indicator.
    treatment_post_col:
        DID treatment variable, normally D = treatment * post.
    standardize_survey:
        Whether to standardize survey variables before interactions are made.
    alpha_rule:
        ``"min"`` selects the alpha with minimum CV error. ``"1se"`` selects
        the largest alpha within one standard error of the minimum.

    Returns
    -------
    fitted_model:
        A ``LassoDIDModel`` object.
    selection_df:
        One row per survey variable with its Lasso coefficient and selection
        indicator.
    diagnostics:
        Sample sizes, selected alpha, scaling information, and CV results.
    """
    survey_columns = unique_list(list(survey_columns))

    if len(survey_columns) == 0:
        raise ValueError("survey_columns cannot be empty.")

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

    missing_cols = [column for column in required_cols if column not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    data = df[required_cols].copy()

    numeric_cols = [outcome_col, post_col, treatment_post_col, weight_col]
    numeric_cols += survey_columns

    for column in numeric_cols:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=required_cols).copy()
    data = data[data[weight_col] > 0].copy()

    if data.empty:
        raise ValueError("No complete observations remain after data cleaning.")

    # Remove survey variables without variation in the current sample.
    valid_survey_columns = [
        column
        for column in survey_columns
        if data[column].nunique(dropna=True) > 1
    ]

    dropped_constant_columns = [
        column for column in survey_columns if column not in valid_survey_columns
    ]

    if len(valid_survey_columns) == 0:
        raise ValueError("All survey variables are constant in this sample.")

    scaling = {}
    if standardize_survey:
        data, scaling = _weighted_standardize(
            data,
            valid_survey_columns,
            data[weight_col],
        )
        valid_survey_columns = list(scaling)

    post_interactions = []
    treatment_interactions = []
    interaction_to_variable = {}

    for column in valid_survey_columns:
        post_name = f"{post_col}_x_{column}"
        treatment_name = f"{treatment_post_col}_x_{column}"

        data[post_name] = data[post_col] * data[column]
        data[treatment_name] = data[treatment_post_col] * data[column]

        post_interactions.append(post_name)
        treatment_interactions.append(treatment_name)
        interaction_to_variable[treatment_name] = column

    residualize_columns = unique_list(
        [outcome_col, treatment_post_col]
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
        [treatment_post_col] + post_interactions
    ].to_numpy(dtype=float)

    candidate_x = residualized[
        treatment_interactions
    ].to_numpy(dtype=float)

    y = residualized[outcome_col].to_numpy(dtype=float)
    weights = work[weight_col].to_numpy(dtype=float)
    groups = work[cv_group_col].to_numpy()

    y_partial, x_partial = _weighted_partial_out(
        y=y,
        z=candidate_x,
        controls=controls,
        weights=weights,
    )

    # Drop interaction columns with no residual variation after controls.
    residual_variance = np.average(
        (x_partial - _weighted_mean(x_partial, weights)) ** 2,
        axis=0,
        weights=weights,
    )
    valid_mask = np.isfinite(residual_variance) & (residual_variance > 1e-14)

    removed_collinear_interactions = [
        interaction_to_variable[name]
        for name, keep in zip(treatment_interactions, valid_mask)
        if not keep
    ]

    treatment_interactions = [
        name for name, keep in zip(treatment_interactions, valid_mask) if keep
    ]
    x_partial = x_partial[:, valid_mask]

    if x_partial.shape[1] == 0:
        raise ValueError(
            "No D × X interactions retain variation after fixed effects and "
            "fixed controls are removed."
        )

    # Standardize the residualized candidate columns for an equal L1 penalty.
    x_mean = _weighted_mean(x_partial, weights)
    x_centered = x_partial - x_mean
    x_scale = np.sqrt(
        np.average(x_centered**2, axis=0, weights=weights)
    )
    x_lasso = x_centered / x_scale

    y_mean = float(np.average(y_partial, weights=weights))
    y_lasso = y_partial - y_mean

    if alphas is None:
        alpha_grid = _make_alpha_grid(
            x=x_lasso,
            y=y_lasso,
            weights=weights,
            n_alphas=n_alphas,
            alpha_min_ratio=alpha_min_ratio,
        )
    else:
        alpha_grid = np.asarray(list(alphas), dtype=float)
        alpha_grid = np.unique(alpha_grid[alpha_grid > 0])[::-1]

        if alpha_grid.size == 0:
            raise ValueError("alphas must contain at least one positive value.")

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

    final_model = Lasso(
        alpha=selected_alpha,
        fit_intercept=False,
        max_iter=max_iter,
        tol=tol,
        selection="cyclic",
        random_state=random_state,
    )
    final_model.fit(x_lasso, y_lasso, sample_weight=weights)

    # Convert coefficients back from the standardized candidate scale.
    coefficients = final_model.coef_ / x_scale
    selected = np.abs(coefficients) > coefficient_tolerance

    selected_variables = [
        interaction_to_variable[name]
        for name, keep in zip(treatment_interactions, selected)
        if keep
    ]

    selection_df = pd.DataFrame(
        {
            "survey_variable": [
                interaction_to_variable[name] for name in treatment_interactions
            ],
            "interaction": treatment_interactions,
            "lasso_coef": coefficients,
            "selected": selected,
        }
    ).sort_values(
        ["selected", "lasso_coef"],
        ascending=[False, False],
        key=lambda series: series.abs() if series.name == "lasso_coef" else series,
    )

    fitted_model = LassoDIDModel(
        model=final_model,
        alpha=selected_alpha,
        survey_columns=valid_survey_columns,
        selected_variables=selected_variables,
        interaction_columns=treatment_interactions,
        control_columns=[treatment_post_col] + post_interactions,
        cv_results=cv_results,
    )

    diagnostics = {
        "alpha": selected_alpha,
        "alpha_rule": alpha_rule,
        "n_obs": len(work),
        "n_entities": work[entity_col].nunique(),
        "n_cv_groups": work[cv_group_col].nunique(),
        "n_candidates": len(treatment_interactions),
        "n_selected": len(selected_variables),
        "selected_variables": selected_variables,
        "dropped_constant_columns": dropped_constant_columns,
        "removed_collinear_interactions": removed_collinear_interactions,
        "survey_scaling": scaling,
        "cv_results": cv_results,
    }

    if print_summary:
        print("\nDID Lasso")
        print("=========")
        print(f"Outcome: {outcome_col}")
        print(f"Observations: {len(work)}")
        print(f"CV groups: {work[cv_group_col].nunique()}")
        print(f"Selected alpha ({alpha_rule}): {selected_alpha:.6g}")
        print(
            f"Selected interactions: {len(selected_variables)} / "
            f"{len(treatment_interactions)}"
        )

        if selected_variables:
            print("Selected survey variables:")
            for variable in selected_variables:
                print(f"  - {variable}")
        else:
            print("No survey variables were selected.")

    return fitted_model, selection_df.reset_index(drop=True), diagnostics


def run_lasso_did_one(
    df: pd.DataFrame,
    outcome_col: str,
    survey_columns: Sequence[str],
    **kwargs,
) -> tuple[LassoDIDModel, pd.DataFrame, dict]:
    """Run DID-Lasso once on the supplied panel."""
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
    **kwargs,
) -> tuple[dict[str, LassoDIDModel], pd.DataFrame, dict[str, dict]]:
    """Run DID-Lasso separately for each cohort.

    Returns
    -------
    cohort_models:
        Fitted model object for each successfully estimated cohort.
    cohort_results_df:
        Stacked survey-variable selection results.
    cohort_diagnostics:
        Diagnostics dictionary keyed by cohort.
    """
    required = [cohort_col, treatment_col, treated_id_col]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required cohort columns: {missing}")

    if cohorts is None:
        cohorts = sorted(df[cohort_col].dropna().unique())

    cohort_models = {}
    cohort_diagnostics = {}
    all_results = []

    for cohort in cohorts:
        cohort_df = df[df[cohort_col] == cohort].copy()

        n_treated = cohort_df.loc[
            cohort_df[treatment_col] == 1,
            treated_id_col,
        ].nunique()

        if n_treated < min_treated:
            print(
                f"Skipping cohort {cohort}: only {n_treated} "
                "treated households"
            )
            continue

        print(
            f"Running Lasso for cohort {cohort}, "
            f"treated households = {n_treated}"
        )

        try:
            fitted_model, selection_df, diagnostics = fit_lasso_did(
                df=cohort_df,
                outcome_col=outcome_col,
                survey_columns=survey_columns,
                print_summary=print_summary,
                **kwargs,
            )

            selection_df[cohort_col] = cohort
            selection_df["outcome"] = outcome_col
            selection_df["n_treated"] = n_treated
            selection_df["alpha"] = diagnostics["alpha"]
            selection_df["n_obs"] = diagnostics["n_obs"]

            preferred_cols = [
                cohort_col,
                "outcome",
                "survey_variable",
                "interaction",
                "lasso_coef",
                "selected",
                "alpha",
                "n_treated",
                "n_obs",
            ]
            selection_df = selection_df[preferred_cols]

            cohort_models[str(cohort)] = fitted_model
            cohort_diagnostics[str(cohort)] = diagnostics
            all_results.append(selection_df)

        except Exception as error:
            print(f"Failed cohort {cohort}: {error}")

    if len(all_results) == 0:
        return cohort_models, pd.DataFrame(), cohort_diagnostics

    cohort_results_df = pd.concat(all_results, ignore_index=True)

    return cohort_models, cohort_results_df, cohort_diagnostics



import matplotlib.pyplot as plt


def plot_lasso_cv(
    fitted_model,
    title=None,
    figsize=(7, 5),
):
    """Plot grouped cross-validation error across Lasso alpha values."""

    cv_df = fitted_model.cv_results.copy()
    selected_alpha = fitted_model.alpha

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        cv_df["alpha"],
        cv_df["mean_cv_mse"],
        marker="o",
        markersize=3,
    )

    ax.fill_between(
        cv_df["alpha"],
        cv_df["mean_cv_mse"] - cv_df["se_cv_mse"],
        cv_df["mean_cv_mse"] + cv_df["se_cv_mse"],
        alpha=0.2,
    )

    ax.axvline(
        selected_alpha,
        linestyle="--",
        label=f"Selected alpha = {selected_alpha:.4g}",
    )

    ax.set_xscale("log")
    ax.invert_xaxis()

    ax.set_xlabel("Lasso alpha")
    ax.set_ylabel("Cross-validation MSE")

    if title is None:
        title = "Lasso Cross-Validation Curve"

    ax.set_title(title)
    ax.legend()

    fig.tight_layout()
    plt.show()

    return fig, ax