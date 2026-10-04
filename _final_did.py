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
    weight_col: str = "match_weight",
    post_col: str = "post",
    treatment_post_col: str = "D",
    cluster_col: str | None = None,
    extra_interactions: Sequence[Sequence[str]] | None = None,
    standardize_survey: bool = False,
    print_summary: bool = True,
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
        outcome_col, entity_col, time_col, weight_col, post_col,
        treatment_post_col, cluster_col, *survey_columns, *interaction_inputs,
    ]))
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    data = df[required].copy()
    numerical = list(dict.fromkeys([
        outcome_col, weight_col, post_col, treatment_post_col,
        *survey_columns, *interaction_inputs,
    ]))
    for c in numerical:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=required).copy()
    data = data.loc[data[weight_col] > 0].copy()
    if data.empty:
        raise ValueError("No complete observations with positive weights remain.")
    if data[entity_col].nunique() < 2 or data[time_col].nunique() < 2:
        raise ValueError("At least two entities and two time periods are needed.")
    if data[cluster_col].nunique() < 2:
        raise ValueError("Cluster-robust SE needs at least two clusters.")

    scaling = {}
    if standardize_survey:
        for c in list(dict.fromkeys([*survey_columns, *interaction_inputs])):
            w = data[weight_col].to_numpy(dtype=float)
            v = data[c].to_numpy(dtype=float)
            mean = float(np.average(v, weights=w))
            sd = float(np.sqrt(np.average((v - mean)**2, weights=w)))
            if sd <= 0:
                raise ValueError(f"Cannot standardize constant variable: {c}")
            data[c] = (v - mean) / sd
            scaling[c] = {"mean": mean, "std": sd}

    terms = list(survey_columns)
    for group in extra_interactions:
        name = "__x__".join(group)
        if name in data.columns:
            raise ValueError(f"Generated interaction name already exists: {name}")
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
    w = data[weight_col].to_numpy(dtype=float)
    rank = np.linalg.matrix_rank(X.to_numpy() * np.sqrt(w)[:, None])
    if rank < X.shape[1]:
        raise ValueError(
            f"Design matrix is rank deficient ({rank}/{X.shape[1]}). "
            "Check collinear regressors, fixed effects, and interaction terms. "
            "For example, post may be absorbed by time fixed effects."
        )
    result = sm.WLS(y, X, weights=w).fit(
        cov_type="cluster",
        cov_kwds={"groups": data[cluster_col].to_numpy(), "use_correction": True},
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
    }
    if print_summary:
        print(f"Manual TWFE DID | outcome={outcome_col} | N={len(data)} "
              f"| entities={diagnostics['n_entities']} "
              f"| clusters={diagnostics['n_clusters']}")
        print(table.to_string(index=False))
    return result, table, diagnostics


def run_manual_did_one(df, outcome_col, survey_columns=(), **kwargs):
    """Run one pooled weighted DID; returns (result, table, diagnostics)."""
    return fit_manual_did(df, outcome_col, survey_columns, **kwargs)


def run_manual_did_by_cohort(
    df, outcome_col, survey_columns=(), cohort_col="cohort", **kwargs
):
    """Run separate DID for each cohort; returns dict[cohort, tuple]."""
    if cohort_col not in df.columns:
        raise ValueError(f"Missing cohort column: {cohort_col}")
    out = {}
    for cohort, part in df.groupby(cohort_col, dropna=True):
        print(f"\n===== Cohort: {cohort} =====")
        out[cohort] = fit_manual_did(part, outcome_col, survey_columns, **kwargs)
    return out
