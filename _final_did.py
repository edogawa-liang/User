"""Weighted two-way fixed-effects DID with user-specified moderators.

Requires: pandas, numpy, statsmodels, patsy.
"""
from __future__ import annotations

from typing import Sequence
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix


def fit_manual_did(
    df: pd.DataFrame,
    outcome_col: str,
    survey_columns: Sequence[str] = (),
    entity_col: str = "entity_id",
    time_col: str = "month_id",
    weight_col: str | None = None,
    post_col: str = "post",
    treatment_post_col: str = "D",
    cluster_col: str | None = None,
    extra_interactions: Sequence[Sequence[str]] | None = None,
    standardize_survey: bool = False,
    print_summary: bool = True,
    center_survey: bool = False,
):
    """Fit weighted TWFE DID, with entity-clustered standard errors.

    X terms: survey_columns plus products in extra_interactions.
    Model: Y ~ D + sum(post*X) + sum(D*X) + entity FE + time FE.
    Asterisk above denotes multiplication, not Patsy expansion.

    Returns (statsmodels_result, coefficient_table, diagnostics).
    """
    cluster_col = cluster_col or entity_col
    survey_columns = list(dict.fromkeys(survey_columns))
    extra_interactions = [tuple(group) for group in (extra_interactions or [])]
    if any(len(group) < 2 for group in extra_interactions):
        raise ValueError("Each extra_interactions group needs at least two columns.")
    interaction_inputs = list(dict.fromkeys(c for group in extra_interactions for c in group))
    required = list(dict.fromkeys([
        outcome_col,
        entity_col,
        time_col,
        post_col,
        treatment_post_col,
        cluster_col,
        *survey_columns,
        *interaction_inputs,
        *([weight_col] if weight_col is not None else []),
    ]))
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    data = df[required].copy()
    numerical = list(dict.fromkeys([
        outcome_col,
        post_col,
        treatment_post_col,
        *survey_columns,
        *interaction_inputs,
        *([weight_col] if weight_col is not None else []),
    ]))
    for c in numerical:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    data = (
        data.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=required)
        .copy()
    )

    if weight_col is not None:
        data = data.loc[data[weight_col] > 0].copy()

    if data.empty:
        raise ValueError("No valid observations remain.")
    if data[entity_col].nunique() < 2 or data[time_col].nunique() < 2:
        raise ValueError("At least two entities and two time periods are needed.")
    if data[cluster_col].nunique() < 2:
        raise ValueError("Cluster-robust SE needs at least two clusters.")

    # ============================================================
    # Standardization / Mean-centering
    # ============================================================

    if standardize_survey and center_survey:
        raise ValueError(
            "Choose either standardize_survey or center_survey."
        )

    scaling = {}

    if standardize_survey:
        for c in list(dict.fromkeys([
            *survey_columns,
            *interaction_inputs
        ])):
            if weight_col is not None:
                w = data[weight_col].to_numpy(dtype=float)
            else:
                w = np.ones(len(data), dtype=float)

            v = data[c].to_numpy(dtype=float)

            mean = float(np.average(v, weights=w))
            sd = float(
                np.sqrt(np.average((v - mean) ** 2, weights=w))
            )

            if sd <= 0:
                raise ValueError(
                    f"Cannot standardize constant variable: {c}"
                )

            data[c] = (v - mean) / sd
            scaling[c] = {"mean": mean, "std": sd}

    # ============================================================
    # Mean-centering (without standardization)
    # ============================================================

    if center_survey:
        for c in list(dict.fromkeys([
            *survey_columns,
            *interaction_inputs
        ])):

            values = data[c].dropna().unique()

            # Keep binary dummy variables as 0/1
            if set(values).issubset({0, 1}):
                continue

            if weight_col is not None:
                w = data[weight_col].to_numpy(dtype=float)
                mean = float(
                    np.average(data[c], weights=w)
                )
            else:
                mean = float(data[c].mean())

            data[c] = data[c] - mean

            scaling[c] = {
                "mean": mean,
                "centered": True
            }

    # ============================================================
    # Build interaction terms
    # ============================================================

    terms = list(survey_columns)

    for group in extra_interactions:
        name = "__x__".join(group)

        if name in data.columns:
            raise ValueError(
                f"Generated interaction name already exists: {name}"
            )

        data[name] = data[list(group)].prod(axis=1)
        terms.append(name)

    terms = list(dict.fromkeys(terms))


    reg_names = [treatment_post_col]
    for term in terms:
        for prefix, base in (("post", post_col), ("D", treatment_post_col)):
            name = f"{prefix}_x_{term}"
            if name in data.columns:
                raise ValueError(f"Generated regressor name already exists: {name}")
            data[name] = data[base] * data[term]
            reg_names.append(name)

    # Patsy encodes entity/time IDs categorically; -1 removes intercept.
    fe = dmatrix(
        '0 + C(_entity_fe) + C(_time_fe)',
        data.assign(
            _entity_fe=pd.Categorical(data[entity_col]),
            _time_fe=pd.Categorical(data[time_col]),
        ),
        return_type="dataframe",
    )
    X = pd.concat([data[reg_names].reset_index(drop=True),
                   fe.reset_index(drop=True)], axis=1).astype(float)
    y = data[outcome_col].to_numpy(dtype=float)
    # ============================================================
    # Weighted / Unweighted estimation
    # ============================================================

    if weight_col is not None:
        w = data[weight_col].to_numpy(dtype=float)
        model = sm.WLS(y, X, weights=w)
        estimation_method = "WLS"

    else:
        w = np.ones(len(data), dtype=float)
        model = sm.OLS(y, X)
        estimation_method = "OLS"


    # ============================================================
    # Step 1: Check fixed-effects rank
    # ============================================================

    sqrt_w = np.sqrt(w)

    FE_w = fe.to_numpy(dtype=float) * sqrt_w[:, None]

    rank_fe = np.linalg.matrix_rank(FE_w)

    print("===== Fixed Effects =====")
    print("FE columns:", FE_w.shape[1])
    print("FE rank:", rank_fe)
    print("FE rank deficiency:", FE_w.shape[1] - rank_fe)

    # ============================================================
    # Step 2: Check whether DID regressors are absorbed by FE
    # ============================================================

    Z = data[reg_names].to_numpy(dtype=float)

    Z_w = Z * sqrt_w[:, None]

    # Project DID regressors onto FE
    coef_fe = np.linalg.lstsq(
        FE_w,
        Z_w,
        rcond=None
    )[0]

    # Residualize DID regressors against FE
    Z_resid = Z_w - FE_w @ coef_fe

    results = []

    for j, name in enumerate(reg_names):

        original_norm = np.linalg.norm(Z_w[:, j])
        residual_norm = np.linalg.norm(Z_resid[:, j])

        ratio = (
            residual_norm / original_norm
            if original_norm > 0
            else 0.0
        )

        results.append({
            "variable": name,
            "remaining_variation_ratio": ratio
        })

    check_table = pd.DataFrame(results)

    print(
        check_table
        .sort_values("remaining_variation_ratio")
        .to_string(index=False)
    )


    # ============================================================
    # Check rank
    # ============================================================

    rank = np.linalg.matrix_rank(
        X.to_numpy() * np.sqrt(w)[:, None]
    )

    from scipy.linalg import qr

    Xw = X.to_numpy(dtype=float) * np.sqrt(w)[:, None]
    

    Q, R, piv = qr(
        Xw,
        pivoting=True,
        mode="economic"
    )

    # 使用 QR 的對角線判斷相依欄位
    diag_R = np.abs(np.diag(R))
    tol = np.finfo(float).eps * max(Xw.shape) * diag_R.max()
    qr_rank = int((diag_R > tol).sum())

    print("\n===== Collinearity Diagnostics =====")
    print("Total columns:", X.shape[1])
    print("Matrix rank:", rank)
    print("QR rank:", qr_rank)
    print("Rank deficiency:", X.shape[1] - qr_rank)

    print("\nDependent columns (one possible set):")
    print(X.columns[piv[qr_rank:]].tolist())


    if rank < X.shape[1]:
        raise ValueError(
            f"Design matrix is rank deficient ({rank}/{X.shape[1]}). "
            "Check collinear regressors, fixed effects, and interaction terms."
        )

    from statsmodels.stats.outliers_influence import (
        variance_inflation_factor
    )

    # Fixed-effects-adjusted VIF
    # Z_resid has already been weighted and residualized against FE

    vif_values = [
        variance_inflation_factor(Z_resid, j)
        for j in range(Z_resid.shape[1])
    ]

    vif_table = pd.DataFrame({
        "variable": reg_names,
        "VIF": vif_values
    })

    # Focus on heterogeneous treatment terms
    vif_heterogeneity = vif_table[
        vif_table["variable"].str.startswith("D_x_")
    ].copy()

    print("\n===== Heterogeneous DID VIF =====")
    print(
        vif_heterogeneity
        .sort_values("VIF", ascending=False)
        .to_string(index=False)
    )

    # ============================================================
    # Fit model
    # ============================================================

    result = model.fit(
        cov_type="cluster",
        cov_kwds={
            "groups": data[cluster_col].to_numpy(),
            "use_correction": True
        },
    )
    ci = result.conf_int()
    table = pd.DataFrame({
        "term": reg_names,
        "coef": result.params.loc[reg_names].to_numpy(),
        "std_error": result.bse.loc[reg_names].to_numpy(),
        "t_or_z": result.tvalues.loc[reg_names].to_numpy(),
        "p_value": result.pvalues.loc[reg_names].to_numpy(),
        "ci_lower": ci.loc[reg_names].iloc[:, 0].to_numpy(),
        "ci_upper": ci.loc[reg_names].iloc[:, 1].to_numpy(),
    })
    diagnostics = {
        "estimation_method": estimation_method,
        "weight_col": weight_col,
        "n_obs": len(data),
        "n_entities": data[entity_col].nunique(),
        "n_periods": data[time_col].nunique(),
        "n_clusters": data[cluster_col].nunique(),
        "survey_columns": survey_columns,
        "moderator_terms": terms,
        "regression_terms": reg_names,
        "survey_scaling": scaling,
        "r_squared": result.rsquared,
        "sample_index": data.index,
        "vif_table": vif_table,
        "vif_heterogeneity": vif_heterogeneity,
    }
    if print_summary:
        print(
            f"Manual TWFE DID ({estimation_method}) "
            f"| outcome={outcome_col} "
            f"| N={len(data)} "
            f"| entities={diagnostics['n_entities']} "
            f"| clusters={diagnostics['n_clusters']}"
        )

        print(table.to_string(index=False))
    return result, table, diagnostics


def run_manual_did_one(df, outcome_col, survey_columns=(), **kwargs):
    """Run one pooled weighted DID; returns (result, table, diagnostics)."""
    return fit_manual_did(df, outcome_col, survey_columns, **kwargs)


def run_manual_did_by_cohort_group(
    df,
    outcome_col,
    survey_columns=(),
    cohort_col="cohort",
    **kwargs
):
    """Run separate heterogeneous DID for 3 cohort groups."""

    if cohort_col not in df.columns:
        raise ValueError(f"Missing cohort column: {cohort_col}")

    data = df.copy()

    month = pd.to_datetime(
        data[cohort_col], errors="coerce"
    ).dt.month

    data["cohort_group"] = np.select(
        [
            month == 3,
            month.between(4, 11),
            month == 12
        ],
        [
            "March",
            "April-November",
            "December"
        ],
        default="Other"
    )

    out = {}

    for group_name in ["March", "April-November", "December"]:

        part = data[
            data["cohort_group"] == group_name
        ].copy()

        if part.empty:
            continue

        print(f"\n===== Cohort Group: {group_name} =====")
        print("Cohorts:", sorted(part[cohort_col].unique()))

        out[group_name] = fit_manual_did(
            part,
            outcome_col,
            survey_columns,
            **kwargs
        )

    return out


def run_manual_did_by_cohort(
    df,
    outcome_col,
    survey_columns=(),
    cohort_col="cohort",
    **kwargs
):
    """Run separate DID for each cohort."""

    if cohort_col not in df.columns:
        raise ValueError(f"Missing cohort column: {cohort_col}")

    out = {}

    for cohort, part in df.groupby(cohort_col, dropna=True):

        print(f"\n===== Cohort: {cohort} =====")

        out[cohort] = fit_manual_did(
            part,
            outcome_col,
            survey_columns,
            **kwargs
        )

    return out