"""ATT-weighted, cohort-specific heterogeneous conditional event study.

Model:
 Y_it = entity FE + calendar-month FE
      + sum_r beta_r (T_i * 1[event_time=r])
      + sum_{j,t} gamma_jt (X_ij * 1[calendar_month=t])
      + sum_{j,r} theta_jr (T_i * 1[event_time=r] * X_ij) + error.

The omitted event time is reference=-1. Survey X must be pre-treatment,
constant within entity, and numeric (encode categorical variables beforehand).
Each cohort is estimated separately. No unsupported pooled cohort inference.
"""
from __future__ import annotations
import warnings
from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.linalg import qr


def _weighted_absorb(frame, columns, entity_col, time_col, weight_col,
                     max_iter=2000, tol=1e-10):
    """Iterative weighted absorption of household and calendar-month FE."""
    r = frame[columns].to_numpy(dtype=float).copy()
    w = frame[weight_col].to_numpy(dtype=float)
    e, _ = pd.factorize(frame[entity_col], sort=False)
    t, _ = pd.factorize(frame[time_col], sort=False)
    es = np.bincount(e, weights=w)
    ts = np.bincount(t, weights=w)
    if np.any(es <= 0) or np.any(ts <= 0):
        raise ValueError('Each entity and month must have positive weight.')
    for _ in range(max_iter):
        old = r.copy()
        for group, denom in ((e, es), (t, ts)):
            sums = np.zeros((len(denom), r.shape[1]))
            np.add.at(sums, group, r * w[:, None])
            r -= (sums / denom[:, None])[group]
        if np.max(np.abs(r - old)) < tol:
            break
    else:
        raise RuntimeError('Weighted FE absorption did not converge.')
    for group, denom in ((e, es), (t, ts)):
        sums = np.zeros((len(denom), r.shape[1]))
        np.add.at(sums, group, r * w[:, None])
        if np.max(np.abs(sums / denom[:, None])) > max(1e-8, 100 * tol):
            raise RuntimeError('Weighted FE residualization failed verification.')
    return r


def fit_heterogeneous_event_study(
    df, outcome_col='top3_mean_consumption', survey_columns: Sequence[str]=(),
    event_col='new_event_time', treatment_col='treatment',
    entity_col='entity_id', time_col='month_id', cluster_col='aID',
    weight_col='propensity_weight', event_window=(-6, 6), reference=-1,
    center_survey=True, max_iter=2000, tol=1e-10, print_summary=True
):
    """Fit ONE cohort. Returns (model, event_table, diagnostics)."""
    features = list(dict.fromkeys(survey_columns))
    if not features:
        raise ValueError('Provide at least one pre-treatment survey variable.')
    if event_window[0] >= event_window[1] or not event_window[0] <= reference <= event_window[1]:
        raise ValueError('Invalid event_window or reference.')
    required = list(dict.fromkeys([outcome_col, event_col, treatment_col,
        entity_col, time_col, cluster_col, *features, *([weight_col] if weight_col else [])]))
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    data = df[required].copy()
    numeric = [outcome_col, event_col, treatment_col, *features]
    if weight_col:
        numeric.append(weight_col)
    for c in dict.fromkeys(numeric):
        data[c] = pd.to_numeric(data[c], errors='coerce')
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=required)
    data = data.loc[data[event_col].between(*event_window)].copy()
    if weight_col:
        data = data.loc[data[weight_col] > 0].copy()
    else:
        weight_col = '__hces_weight__'
        data[weight_col] = 1.0
    if data.empty or data[treatment_col].nunique() != 2 or not data[treatment_col].isin([0,1]).all():
        raise ValueError('Need nonempty data with both treated and control groups (0/1).')
    if data[cluster_col].nunique() < 2:
        raise ValueError('Need at least two independent clusters.')
    if data.duplicated([entity_col, time_col]).any():
        raise ValueError('Duplicate entity-time observations; run separately by cohort.')
    if data.groupby(entity_col)[treatment_col].nunique().gt(1).any():
        raise ValueError('Treatment varies within entity.')
    if data.groupby(time_col)[event_col].nunique().gt(1).any():
        raise ValueError('One calendar month has multiple event times; split by cohort.')
    if data.loc[data[event_col] == reference, treatment_col].nunique() != 2:
        raise ValueError('Both groups need observations at reference event time.')
    for f in features:
        if data.groupby(entity_col)[f].nunique().gt(1).any():
            raise ValueError(f'{f} changes within entity; use pre-treatment baseline X.')
        if data[f].nunique() < 2:
            raise ValueError(f'{f} is constant in this cohort; remove it.')

    # Weighted household-level means avoid overweighting households with more observed months.
    household = data.drop_duplicates(entity_col)
    centers = {}
    raw_ranges = {}
    for f in features:
        centers[f] = float(np.average(household[f], weights=household[weight_col])) if center_survey else 0.0
        raw_ranges[f] = (float(household[f].min()), float(household[f].max()))
        data[f'__x{features.index(f)}'] = data[f] - centers[f]

    periods = sorted(data[event_col].astype(int).unique())
    months = sorted(data[time_col].unique().tolist(), key=str)
    event_terms, interaction_terms, conditional_terms = {}, {}, []
    for k in periods:
        if k == reference:
            continue
        if data.loc[data[event_col] == k, treatment_col].nunique() != 2:
            warnings.warn(f'Skipping event {k}: one group absent.')
            continue
        term = f'event_{"m" if k < 0 else "p"}{abs(k)}'
        data[term] = ((data[event_col] == k) & (data[treatment_col] == 1)).astype(float)
        event_terms[k] = term
        for j, f in enumerate(features):
            interaction = f'{term}_x{j}'
            data[interaction] = data[term] * data[f'__x{j}']
            interaction_terms[(k, f)] = interaction
    if not event_terms:
        raise ValueError('No estimable event-time terms.')
    for j, f in enumerate(features):
        for m, month in enumerate(months[1:], start=1):
            term = f'x{j}_month{m}'
            data[term] = data[f'__x{j}'] * (data[time_col] == month).astype(float)
            conditional_terms.append(term)
    regressors = list(event_terms.values()) + list(interaction_terms.values()) + conditional_terms
    resid = _weighted_absorb(data, [outcome_col] + regressors,
                             entity_col, time_col, weight_col, max_iter, tol)
    y, x = resid[:, 0], resid[:, 1:]
    weights = data[weight_col].to_numpy(dtype=float)
    xw = x * np.sqrt(weights)[:, None]
    _, rr, piv = qr(xw, pivoting=True, mode='economic')
    diag = np.abs(np.diag(rr))
    rank_tol = max(xw.shape) * np.finfo(float).eps * (diag.max() if len(diag) else 1)
    rank = int(np.sum(diag > rank_tol))
    if rank < x.shape[1]:
        bad = [regressors[j] for j in piv[rank:]]
        raise ValueError(f'Collinear after FE absorption: {bad[:15]}. Try fewer X, remove redundant dummies, or narrow event window.')
    result = sm.WLS(y, x, weights=weights).fit(
        cov_type='cluster', cov_kwds={'groups': data[cluster_col].to_numpy(), 'use_correction': True})
    positions = {term: i for i, term in enumerate(regressors)}
    records = []
    for k, term in event_terms.items():
        i = positions[term]
        b, se = float(result.params[i]), float(result.bse[i])
        records.append({'outcome': outcome_col, 'event_time': k, 'variable': '(baseline)',
                        'term': term, 'coef': b, 'std_error': se,
                        'ci_lower': b-1.96*se, 'ci_upper': b+1.96*se,
                        'p_value': float(result.pvalues[i])})
        for f in features:
            term2 = interaction_terms[(k, f)]
            i2 = positions[term2]
            b2, se2 = float(result.params[i2]), float(result.bse[i2])
            records.append({'outcome': outcome_col, 'event_time': k, 'variable': f,
                            'term': term2, 'coef': b2, 'std_error': se2,
                            'ci_lower': b2-1.96*se2, 'ci_upper': b2+1.96*se2,
                            'p_value': float(result.pvalues[i2])})
    table = pd.DataFrame(records)
    diagnostics = {'n_obs': len(data), 'n_entities': data[entity_col].nunique(),
        'n_clusters': data[cluster_col].nunique(), 'n_periods': len(months),
        'survey_columns': features, 'centers': centers, 'raw_ranges': raw_ranges,
        'event_terms': event_terms, 'interaction_terms': interaction_terms,
        'regressors': regressors, 'positions': positions, 'reference': reference,
        'weight_col': None if weight_col == '__hces_weight__' else weight_col,
        'sample_index': data.index, 'household_baseline': household[[entity_col,*features]].copy()}
    if print_summary:
        print(f'Heterogeneous conditional event study: N={len(data)}, entities={diagnostics["n_entities"]}, '
              f'clusters={diagnostics["n_clusters"]}, survey X={features}')
    return result, table, diagnostics


def run_heterogeneous_event_study_by_cohort(
    df, outcome_col='top3_mean_consumption', survey_columns=(),
    cohort_col='cohort_id', min_treated=30, min_control=1,
    raise_on_error=False, **kwargs
):
    """Return (models_by_cohort, coefficient_table, diagnostics_by_cohort)."""
    if cohort_col not in df.columns:
        raise ValueError(f'Missing cohort column: {cohort_col}')
    treatment_col = kwargs.get('treatment_col', 'treatment')
    entity_col = kwargs.get('entity_col', 'entity_id')
    models, tables, diagnostics = {}, [], {}
    for cohort, part in df.groupby(cohort_col, dropna=True):
        nt = part.loc[part[treatment_col] == 1, entity_col].nunique()
        nc = part.loc[part[treatment_col] == 0, entity_col].nunique()
        if nt < min_treated or nc < min_control:
            warnings.warn(f'Skipping cohort {cohort}: treated={nt}, control={nc}')
            continue
        try:
            model, table, diag = fit_heterogeneous_event_study(
                part, outcome_col=outcome_col, survey_columns=survey_columns, **kwargs)
            table['cohort'] = cohort
            table['n_treated'] = nt
            table['n_control'] = nc
            models[cohort], diagnostics[cohort] = model, diag
            tables.append(table)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            if raise_on_error:
                raise
            warnings.warn(f'Cohort {cohort} failed: {exc}')
    return models, pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(), diagnostics


def _wald(model, diagnostics, terms):
    if not terms:
        return {'n_restrictions': 0, 'wald_statistic': np.nan, 'p_value': np.nan}
    r = np.zeros((len(terms), len(model.params)))
    for j, term in enumerate(terms):
        r[j, diagnostics['positions'][term]] = 1.0
    test = model.wald_test(r, scalar=True)
    return {'n_restrictions': len(terms),
            'wald_statistic': float(np.asarray(test.statistic).item()),
            'p_value': float(np.asarray(test.pvalue).item())}


def test_heterogeneous_pretrends(model, diagnostics, reference=None):
    """Tests: baseline leads, each X's lead interactions, and FULL joint leads.

    A non-significant test is NOT proof of parallel trends. Beware low power.
    """
    ref = diagnostics['reference'] if reference is None else reference
    base = [term for k, term in diagnostics['event_terms'].items() if k < ref]
    if not base:
        raise ValueError('No pre-reference event coefficients.')
    out = [{'test': 'baseline_leads', 'variable': '(baseline)', **_wald(model, diagnostics, base)}]
    all_terms = base.copy()
    for f in diagnostics['survey_columns']:
        terms = [term for (k, var), term in diagnostics['interaction_terms'].items()
                 if var == f and k < ref]
        out.append({'test': 'heterogeneity_leads', 'variable': f, **_wald(model, diagnostics, terms)})
        all_terms.extend(terms)
    out.append({'test': 'full_joint_pretrends', 'variable': '(all)',
                **_wald(model, diagnostics, all_terms)})
    return pd.DataFrame(out)


def run_heterogeneous_pretrend_tests(models, diagnostics):
    tables = []
    for cohort, model in models.items():
        try:
            t = test_heterogeneous_pretrends(model, diagnostics[cohort])
            t.insert(0, 'cohort', cohort)
            tables.append(t)
        except (ValueError, RuntimeError) as exc:
            warnings.warn(f'Pretrend test failed for {cohort}: {exc}')
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def predict_event_effects(model, diagnostics, variable, values, other_values=None):
    """Conditional treated-control dynamic contrasts at user-specified RAW X values.

    Other X values default to weighted baseline means used for centering.
    Correct delta-method CIs include all covariance terms.
    """
    features = diagnostics['survey_columns']
    if variable not in features:
        raise ValueError(f'Unknown variable {variable}; choose from {features}')
    other_values = dict(other_values or {})
    unknown = set(other_values) - set(features)
    if unknown:
        raise ValueError(f'Unknown other_values keys: {unknown}')
    for f, val in other_values.items():
        if not np.isfinite(float(val)):
            raise ValueError(f'Non-finite fixed value for {f}')
    cov = np.asarray(model.cov_params())
    params = np.asarray(model.params)
    records = []
    for value in values:
        if not np.isfinite(float(value)):
            raise ValueError('Non-finite plotted value')
        raw = {f: other_values.get(f, diagnostics['centers'][f]) for f in features}
        raw[variable] = float(value)
        for k in sorted(diagnostics['event_terms']):
            contrast = np.zeros(len(params))
            contrast[diagnostics['positions'][diagnostics['event_terms'][k]]] = 1.0
            for f in features:
                term = diagnostics['interaction_terms'][(k, f)]
                contrast[diagnostics['positions'][term]] = raw[f] - diagnostics['centers'][f]
            b = float(contrast @ params)
            variance = float(contrast @ cov @ contrast)
            se = float(np.sqrt(max(variance, 0)))
            records.append({'event_time': k, 'variable': variable, 'value': float(value),
                            'coef': b, 'std_error': se, 'ci_lower': b-1.96*se,
                            'ci_upper': b+1.96*se})
        records.append({'event_time': diagnostics['reference'], 'variable': variable,
                        'value': float(value), 'coef': 0.0, 'std_error': np.nan,
                        'ci_lower': np.nan, 'ci_upper': np.nan})
    return pd.DataFrame(records).sort_values(['value', 'event_time']).reset_index(drop=True)


def plot_heterogeneous_event_study(model, diagnostics, variable, values=None,
                                   other_values=None, title=None, ax=None,
                                   figsize=(8, 5), save_path=None, show=True):
    """Plot two (or more) conditional dynamic effects with 95% CIs for one X.

    Default values: 0/1 for binary X; otherwise 25th/75th household quantiles.
    """
    if values is None:
        x = diagnostics['household_baseline'][variable]
        if set(x.unique()).issubset({0, 1}):
            values = [0.0, 1.0]
        else:
            values = [float(x.quantile(.25)), float(x.quantile(.75))]
    values = list(dict.fromkeys(float(v) for v in values))
    if len(values) < 2:
        raise ValueError('Need at least two distinct X values; pass values=[low, high].')
    table = predict_event_effects(model, diagnostics, variable, values, other_values)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    for value, part in table.groupby('value', sort=False):
        part = part.sort_values('event_time')
        ax.plot(part['event_time'], part['coef'], marker='o', label=f'{variable}={value:g}')
        mask = part['event_time'] != diagnostics['reference']
        ax.fill_between(part.loc[mask, 'event_time'].to_numpy(dtype=float),
                        part.loc[mask, 'ci_lower'].to_numpy(dtype=float),
                        part.loc[mask, 'ci_upper'].to_numpy(dtype=float), alpha=.16)
    ax.axhline(0, color='gray', linestyle='--', linewidth=1)
    ax.axvline(-.5, color='gray', linestyle=':', linewidth=1)
    ax.set_xlabel('Relative selected observation period (new_event_time)')
    ax.set_ylabel('Conditional treated-control difference vs reference')
    ax.set_title(title or f'Heterogeneous Event Study: {variable}')
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    return fig, ax, table


def plot_heterogeneous_event_study_by_cohort(models, diagnostics, variables=None,
                                             save_dir=None, show=True):
    """Plot each X separately for each cohort; returns dict[(cohort, X)]."""
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
    figures = {}
    for cohort, model in models.items():
        diag = diagnostics[cohort]
        for f in (list(variables) if variables is not None else diag['survey_columns']):
            filename = None
            if save_dir is not None:
                safe = lambda s: ''.join(c if c.isalnum() or c in '-_' else '_' for c in str(s))
                filename = str(Path(save_dir) / f'heterogeneous_{safe(cohort)}_{safe(f)}.png')
            figures[(cohort, f)] = plot_heterogeneous_event_study(
                model, diag, f, title=f'Cohort {cohort}: {f}',
                save_path=filename, show=show)
    return figures


__all__ = ['fit_heterogeneous_event_study', 'run_heterogeneous_event_study_by_cohort',
           'test_heterogeneous_pretrends', 'run_heterogeneous_pretrend_tests',
           'predict_event_effects', 'plot_heterogeneous_event_study',
           'plot_heterogeneous_event_study_by_cohort']


# ---- Cohort-aware pooled inference for Overall and Cohort Group ----
def _fit_stacked_heterogeneous(df, survey_columns, outcome_col='top3_mean_consumption',
                               cohort_col='cohort_id', group_col=None, min_treated=30,
                               min_control=1, event_col='new_event_time',
                               treatment_col='treatment', entity_col='entity_id',
                               time_col='month_id', cluster_col='aID',
                               weight_col='propensity_weight', event_window=(-6, 6),
                               reference=-1, center_survey=True, max_iter=2000,
                               tol=1e-10, print_summary=True):
    """Stack cohort-specific designs; cluster jointly by physical household.

    Calendar-month FE and X-by-calendar-month effects are COHORT-SPECIFIC.
    Dynamic effects are first estimated per cohort and then aggregated using
    treated-household counts. Cross-cohort covariance is retained via a single
    stacked cluster-robust fit. Grouping never mixes event times within a cohort.
    """
    features = list(dict.fromkeys(survey_columns))
    if not features:
        raise ValueError('At least one survey variable is required.')
    if not event_window[0] <= reference <= event_window[1]:
        raise ValueError('reference must lie in event_window')
    needed = [outcome_col, cohort_col, event_col, treatment_col, entity_col,
              time_col, cluster_col, *features]
    if weight_col:
        needed.append(weight_col)
    if group_col:
        needed.append(group_col)
    missing = set(needed) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    needed = list(dict.fromkeys(needed))
    data = df[needed].copy()
    for c in [outcome_col, event_col, treatment_col, *features] + ([weight_col] if weight_col else []):
        data[c] = pd.to_numeric(data[c], errors='coerce')
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=needed)
    data = data.loc[data[event_col].between(*event_window)].copy()
    if not weight_col:
        weight_col = '__stack_weight__'
        data[weight_col] = 1.0
    data = data.loc[data[weight_col] > 0].copy()
    if data.empty:
        raise ValueError('No usable observations')
    if data.duplicated([entity_col, cohort_col, time_col]).any():
        raise ValueError('Duplicate household-cohort-month records')
    if not data[treatment_col].isin([0,1]).all():
        raise ValueError('treatment must be binary')
    # Retain only cohorts with a viable design; require identical estimable
    # event periods across cohorts for a clearly defined aggregate estimand.
    valid = []
    for c, part in data.groupby(cohort_col):
        nt = part.loc[part[treatment_col] == 1, entity_col].nunique()
        nc = part.loc[part[treatment_col] == 0, entity_col].nunique()
        if nt < min_treated or nc < min_control:
            warnings.warn(f'Skipping cohort {c}: treated={nt}, control={nc}')
            continue
        if part.loc[part[event_col] == reference, treatment_col].nunique() != 2:
            warnings.warn(f'Skipping cohort {c}: missing reference groups')
            continue
        if part.groupby(time_col)[event_col].nunique().gt(1).any():
            raise ValueError(f'Cohort {c} has multiple event times per calendar month')
        valid.append(c)
    data = data.loc[data[cohort_col].isin(valid)].copy()
    if data.empty:
        raise ValueError('No eligible cohorts')
    if data.groupby([cohort_col, entity_col])[treatment_col].nunique().gt(1).any():
        raise ValueError('Treatment varies within cohort-household')
    for f in features:
        if data.groupby([cohort_col, entity_col])[f].nunique().gt(1).any():
            raise ValueError(f'{f} varies within household-cohort; use baseline survey')
    cohort_periods = {}
    for c, part in data.groupby(cohort_col):
        cohort_periods[c] = set(int(k) for k, t in part.groupby(event_col)
                                if k != reference and t[treatment_col].nunique() == 2)
    common = set.intersection(*cohort_periods.values())
    if not common:
        raise ValueError('No common estimable event periods across cohorts')
    if any(periods != common for periods in cohort_periods.values()):
        warnings.warn('Some event periods are not available in every cohort; '
                      'aggregating only periods common to all cohorts.')
    periods = sorted(common)
    data['__stack_entity__'] = (data[cohort_col].astype(str) + '|' +
                                 data[entity_col].astype(str))
    data['__stack_month__'] = (data[cohort_col].astype(str) + '|' +
                                data[time_col].astype(str))
    # A household can appear in multiple cohorts: physical aID is the cluster.
    household = data.drop_duplicates([cohort_col, entity_col])
    centers = {}
    for f in features:
        centers[f] = float(np.average(household[f], weights=household[weight_col])) if center_survey else 0.0
        data[f'__center_{features.index(f)}__'] = data[f] - centers[f]
    event_terms, interaction_terms, regressors = {}, {}, []
    cohort_keys = list(data[cohort_col].drop_duplicates().sort_values())
    for ci, cohort in enumerate(cohort_keys):
        mask_c = (data[cohort_col] == cohort).to_numpy(dtype=float)
        for k in periods:
            term = f'c{ci}_event_{"m" if k < 0 else "p"}{abs(k)}'
            data[term] = mask_c * (data[event_col] == k).to_numpy(dtype=float) * data[treatment_col].to_numpy(dtype=float)
            event_terms[(cohort, k)] = term
            regressors.append(term)
            for j, f in enumerate(features):
                term2 = f'{term}_x{j}'
                data[term2] = data[term] * data[f'__center_{j}__']
                interaction_terms[(cohort, k, f)] = term2
                regressors.append(term2)
        months = sorted(data.loc[data[cohort_col] == cohort, time_col].unique(), key=str)
        for j, f in enumerate(features):
            for mi, month in enumerate(months[1:], 1):
                term = f'c{ci}_x{j}_month{mi}'
                data[term] = mask_c * (data[time_col] == month).to_numpy(dtype=float) * data[f'__center_{j}__']
                regressors.append(term)
    r = _weighted_absorb(data, [outcome_col] + regressors,
                         '__stack_entity__', '__stack_month__', weight_col,
                         max_iter, tol)
    y, x = r[:, 0], r[:, 1:]
    weights = data[weight_col].to_numpy(dtype=float)
    _, rr, piv = qr(x * np.sqrt(weights)[:, None], pivoting=True, mode='economic')
    diagonal = np.abs(np.diag(rr))
    rank_tol = max(x.shape) * np.finfo(float).eps * (diagonal.max() if len(diagonal) else 1)
    rank = int(np.sum(diagonal > rank_tol))
    if rank < len(regressors):
        bad = [regressors[j] for j in piv[rank:]]
        raise ValueError(f'Collinear stacked design: {bad[:12]}. Reduce survey variables or window.')
    model = sm.WLS(y, x, weights=weights).fit(
        cov_type='cluster', cov_kwds={'groups': data[cluster_col].to_numpy(), 'use_correction': True})
    n_treated = household.loc[household[treatment_col] == 1].groupby(cohort_col)[entity_col].nunique()
    shares = {c: float(n_treated[c] / n_treated.sum()) for c in cohort_keys}
    diag = {'survey_columns': features, 'centers': centers,
            'event_terms': event_terms, 'interaction_terms': interaction_terms,
            'regressors': regressors, 'positions': {t:i for i,t in enumerate(regressors)},
            'cohorts': cohort_keys, 'shares': shares, 'periods': periods,
            'reference': reference, 'n_obs': len(data),
            'n_clusters': data[cluster_col].nunique(),
            'household_baseline': household[[cohort_col,entity_col,*features]].copy(),
            'group': group_col}
    if print_summary:
        print(f'Stacked heterogeneous event study: {len(cohort_keys)} cohorts, '
              f'{len(data)} rows, {diag["n_clusters"]} physical-household clusters')
    return model, _stacked_coefficient_table(model, diag, outcome_col), diag


def _aggregate_contrast(diagnostics, event_time, raw_values):
    vec = np.zeros(len(diagnostics['regressors']))
    for c, share in diagnostics['shares'].items():
        base = diagnostics['event_terms'][(c, event_time)]
        vec[diagnostics['positions'][base]] += share
        for f in diagnostics['survey_columns']:
            term = diagnostics['interaction_terms'][(c, event_time, f)]
            vec[diagnostics['positions'][term]] += share * (raw_values[f] - diagnostics['centers'][f])
    return vec


def _contrast_result(model, vec):
    b = float(vec @ np.asarray(model.params))
    variance = float(vec @ np.asarray(model.cov_params()) @ vec)
    se = float(np.sqrt(max(variance, 0)))
    return {'coef': b, 'std_error': se, 'ci_lower': b - 1.96*se,
            'ci_upper': b + 1.96*se}


def _stacked_coefficient_table(model, diag, outcome):
    rows = []
    for k in diag['periods']:
        for f in ['(baseline)', *diag['survey_columns']]:
            vec = np.zeros(len(diag['regressors']))
            for c, share in diag['shares'].items():
                term = diag['event_terms'][(c,k)] if f == '(baseline)' else diag['interaction_terms'][(c,k,f)]
                vec[diag['positions'][term]] = share
            rows.append({'outcome':outcome, 'event_time':k, 'variable':f,
                         **_contrast_result(model,vec)})
    return pd.DataFrame(rows)


def run_heterogeneous_event_study_overall(
        df, outcome_col='top3_mean_consumption', survey_columns=(),
        cohort_col='cohort_id', min_treated=30, min_control=1,
        event_col='new_event_time', treatment_col='treatment',
        entity_col='entity_id', time_col='month_id', cluster_col='aID',
        weight_col='propensity_weight', event_window=(-6, 6),
        reference=-1, center_survey=True, max_iter=2000,
        tol=1e-10, print_summary=True):
    """Pooled Overall: one shared event-time effect and X interaction per k.

    Uses pooled calendar-month FE and entity FE, as in the original Overall
    event study. Keeps the original heterogeneous output/plot APIs.
    """
    features = list(dict.fromkeys(survey_columns))
    if not features:
        raise ValueError('At least one survey variable is required.')
    if not event_window[0] <= reference <= event_window[1]:
        raise ValueError('reference must lie in event_window')
    needed = list(dict.fromkeys([outcome_col, cohort_col, event_col,
        treatment_col, entity_col, time_col, cluster_col, *features,
        *([weight_col] if weight_col else [])]))
    missing = set(needed) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    data = df[needed].copy()
    for c in [outcome_col, event_col, treatment_col, *features] + ([weight_col] if weight_col else []):
        data[c] = pd.to_numeric(data[c], errors='coerce')
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=needed)
    data = data.loc[data[event_col].between(*event_window)].copy()
    if not weight_col:
        weight_col = '__overall_weight__'
        data[weight_col] = 1.0
    data = data.loc[data[weight_col] > 0].copy()
    if data.empty or not data[treatment_col].isin([0, 1]).all():
        raise ValueError('No usable observations or treatment is not binary')
    if data.duplicated([entity_col, time_col]).any():
        raise ValueError('Duplicate entity-month rows; ensure entity_id identifies cohort-household')
    if data.groupby(entity_col)[treatment_col].nunique().gt(1).any():
        raise ValueError('Treatment varies within entity')
    for f in features:
        if data.groupby(entity_col)[f].nunique().gt(1).any():
            raise ValueError(f'{f} varies within entity; use baseline X')
    # Pooled Overall: DO NOT filter cohorts by their individual treated/control
    # counts or reference-period composition. The model estimates one common
    # coefficient per event time using the combined sample.
    valid = sorted(data[cohort_col].unique().tolist(), key=str)
    if data[treatment_col].nunique() != 2:
        raise ValueError('Pooled sample must contain treated and control observations')
    if data.loc[data[event_col] == reference, treatment_col].nunique() != 2:
        warnings.warn('Pooled reference period does not contain both treatment groups; interpret event-study coefficients cautiously.')
    if data[cluster_col].nunique() < 2:
        raise ValueError('Need at least two clusters')
    household = data.drop_duplicates(entity_col)
    centers = {}
    for j, f in enumerate(features):
        centers[f] = float(np.average(household[f], weights=household[weight_col])) if center_survey else 0.0
        data[f'__center_{j}__'] = data[f] - centers[f]
    periods = sorted(int(k) for k, part in data.groupby(event_col)
                     if k != reference and part[treatment_col].nunique() == 2)
    if not periods:
        raise ValueError('No estimable pooled event periods')
    event_terms, interaction_terms, regressors = {}, {}, []
    for k in periods:
        term = f'overall_event_{"m" if k < 0 else "p"}{abs(k)}'
        data[term] = ((data[event_col] == k) & (data[treatment_col] == 1)).astype(float)
        event_terms[('overall', k)] = term
        regressors.append(term)
        for j, f in enumerate(features):
            iterm = f'{term}_x{j}'
            data[iterm] = data[term] * data[f'__center_{j}__']
            interaction_terms[('overall', k, f)] = iterm
            regressors.append(iterm)
    months = sorted(data[time_col].unique(), key=str)
    for j, f in enumerate(features):
        for mi, month in enumerate(months[1:], 1):
            term = f'x{j}_month{mi}'
            data[term] = (data[time_col] == month).astype(float) * data[f'__center_{j}__']
            regressors.append(term)
    r = _weighted_absorb(data, [outcome_col] + regressors,
                         entity_col, time_col, weight_col, max_iter, tol)
    y, x = r[:, 0], r[:, 1:]
    weights = data[weight_col].to_numpy(dtype=float)
    _, rr, piv = qr(x * np.sqrt(weights)[:, None], pivoting=True, mode='economic')
    diagonal = np.abs(np.diag(rr))
    rank_tol = max(x.shape) * np.finfo(float).eps * (diagonal.max() if len(diagonal) else 1)
    rank = int(np.sum(diagonal > rank_tol))
    if rank < len(regressors):
        bad = [regressors[j] for j in piv[rank:]]
        raise ValueError(f'Collinear pooled design: {bad[:12]}. Reduce survey variables or window.')
    model = sm.WLS(y, x, weights=weights).fit(
        cov_type='cluster', cov_kwds={'groups': data[cluster_col].to_numpy(), 'use_correction': True})
    diag = {'survey_columns': features, 'centers': centers,
            'event_terms': event_terms, 'interaction_terms': interaction_terms,
            'regressors': regressors, 'positions': {t: i for i, t in enumerate(regressors)},
            'cohorts': sorted(valid), 'shares': {'overall': 1.0},
            'periods': periods, 'reference': reference, 'n_obs': len(data),
            'n_clusters': data[cluster_col].nunique(),
            'household_baseline': household[[cohort_col, entity_col, *features]].copy(),
            'group': None, 'estimator': 'pooled_overall', 'weight_col': weight_col}
    if print_summary:
        print(f'Pooled heterogeneous event study: {len(valid)} cohorts, '
              f'{len(data)} rows, {diag["n_clusters"]} physical-household clusters')
    return model, _stacked_coefficient_table(model, diag, outcome_col), diag


def run_heterogeneous_event_study_by_cohort_group(
        df, outcome_col='top3_mean_consumption', survey_columns=(),
        cohort_group_col='cohort_group', raise_on_error=False,
        use_existing_groups=False, **kwargs):
    """Estimate cohort-specific effects and aggregate within three 2025 groups.

    Groups are exactly 2025-03, 2025-04 through 2025-11, and 2025-12.
    The middle group uses a joint stacked cohort-specific regression, then
    treated-entity-count weighting, with physical-household clustered SE.

    Set use_existing_groups=True to use a pre-existing cohort_group column
    instead of the explicit 2025 group definition.
    """
    cohort_col = kwargs.get('cohort_col', 'cohort_id')
    if not use_existing_groups or cohort_group_col not in df.columns:
        if cohort_col not in df.columns:
            raise ValueError(f'Missing cohort column {cohort_col}')
        cohort_dates = pd.to_datetime(df[cohort_col].astype(str), errors='coerce')
        if cohort_dates.isna().any():
            raise ValueError('Could not parse cohort dates for cohort groups')
        month = cohort_dates.dt.to_period('M').astype(str)
        groups = np.select(
            [month.eq('2025-03'), month.between('2025-04', '2025-11'), month.eq('2025-12')],
            ['2025-03', '2025-04 to 2025-11', '2025-12'], default='')
        if (groups == '').any():
            other = sorted(month[groups == ''].unique().tolist())
            raise ValueError(f'Cohorts outside requested three groups: {other}')
        df = df.copy()
        df[cohort_group_col] = groups
    models, tables, diagnostics = {}, [], {}
    for group, part in df.groupby(cohort_group_col, dropna=True):
        try:
            model, table, diag = _fit_stacked_heterogeneous(
                part, survey_columns, outcome_col=outcome_col, **kwargs)
            table[cohort_group_col] = group
            models[group], diagnostics[group] = model, diag
            tables.append(table)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            if raise_on_error:
                raise
            warnings.warn(f'Group {group} failed: {exc}')
    return models, pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(), diagnostics


def predict_aggregated_event_effects(model, diagnostics, variable, values,
                                     other_values=None):
    """Correct covariance-based CI for cohort-aggregated conditional effects."""
    features = diagnostics['survey_columns']
    if variable not in features:
        raise ValueError(f'Unknown variable {variable}')
    other_values = dict(other_values or {})
    if set(other_values) - set(features):
        raise ValueError('Unknown fixed survey variables')
    rows = []
    for value in values:
        raw = {f: float(other_values.get(f, diagnostics['centers'][f])) for f in features}
        raw[variable] = float(value)
        for k in diagnostics['periods']:
            vec = _aggregate_contrast(diagnostics, k, raw)
            rows.append({'event_time':k, 'variable':variable, 'value':float(value),
                         **_contrast_result(model,vec)})
        rows.append({'event_time':diagnostics['reference'], 'variable':variable,
                     'value':float(value), 'coef':0., 'std_error':np.nan,
                     'ci_lower':np.nan, 'ci_upper':np.nan})
    return pd.DataFrame(rows).sort_values(['value','event_time']).reset_index(drop=True)



def plot_aggregated_heterogeneous_event_study(
    model,
    diagnostics,
    variable,
    values=None,
    other_values=None,
    title=None,
    ax=None,
    figsize=(7, 5),
    save_path=None,
    show=True,
    variable_map=None,
    legend_map=None,
    legend_loc="upper right",
    dpi=120,
    ylim=None,
):
    """
    Plot overall or cohort-group conditional dynamic effects
    with shaded 95% confidence intervals.

    Figure settings are consistent with the baseline event-study plots.
    """

    # ========================================================
    # 1. Select feature values
    # ========================================================

    if values is None:
        x = diagnostics["household_baseline"][variable].dropna()

        if set(x.unique()).issubset({0, 1}):
            values = [0., 1.]
        else:
            values = [
                float(x.quantile(.25)),
                float(x.quantile(.75)),
            ]

    values = list(dict.fromkeys(float(v) for v in values))

    if len(values) < 2:
        raise ValueError("Need two distinct feature values")

    # ========================================================
    # 2. Estimate conditional dynamic effects
    # ========================================================

    table = predict_aggregated_event_effects(
        model,
        diagnostics,
        variable,
        values,
        other_values,
    )

    # ========================================================
    # 3. Initialize figure
    # ========================================================

    if ax is None:
        fig, ax = plt.subplots(
            figsize=figsize,
            dpi=dpi,
        )
    else:
        fig = ax.figure

    variable_map = variable_map or {}
    legend_map = legend_map or {}

    reference = diagnostics["reference"]

    # ========================================================
    # 4. Reference lines
    # ========================================================

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
        color="tab:blue",
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1,
        color="tab:blue",
    )

    # ========================================================
    # 5. Plot conditional effects
    # ========================================================

    for value, part in table.groupby("value", sort=False):

        part = part.sort_values("event_time")

        # Legend label
        mapping = legend_map.get(variable)

        if callable(mapping):
            label = mapping(value)

        elif isinstance(mapping, dict):
            label = mapping.get(value, f"Value = {value:g}")

        else:
            label = f"Value = {value:g}"

        # Exclude omitted reference period
        p = part.loc[part["event_time"] != reference]

        # Estimated effects
        line, = ax.plot(
            p["event_time"],
            p["coef"],
            marker="o",
            markersize=6,
            linewidth=2,
            label=label,
        )

        # 95% confidence intervals
        ax.fill_between(
            p["event_time"].to_numpy(dtype=float),
            p["ci_lower"].to_numpy(dtype=float),
            p["ci_upper"].to_numpy(dtype=float),
            color=line.get_color(),
            alpha=0.2,
        )

    # ========================================================
    # 6. Axis limits
    # ========================================================

    if ylim is not None:
        ax.set_ylim(ylim)

    # ========================================================
    # 7. Axis labels and title
    # ========================================================

    ax.set_xlabel(
        "Event Time Relative to Tariff Exposure",
        fontsize=10,
    )

    ax.set_ylabel(
        "Estimated Conditional Treatment Effect",
        fontsize=10,
    )

    if title is None:
        title = variable_map.get(variable, variable)

    ax.set_title(
        title,
        fontsize=12,
    )

    # ========================================================
    # 8. Axis formatting and legend
    # ========================================================

    ax.tick_params(
        axis="both",
        labelsize=10,
    )

    ax.grid(False)

    ax.legend(
        fontsize=10,
        loc=legend_loc,
        frameon=True,
    )

    fig.tight_layout()

    # ========================================================
    # 9. Save and display
    # ========================================================

    if save_path:
        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight",
        )

    if show:
        plt.show()

    return fig, ax, table

def test_aggregated_heterogeneous_pretrends(model, diagnostics):
    """Wald tests of AGGREGATED pre-leads (not all individual cohort leads)."""
    pre = [k for k in diagnostics['periods'] if k < diagnostics['reference']]
    if not pre:
        raise ValueError('No pre-reference periods')
    features = diagnostics['survey_columns']
    rows = []
    blocks = {}
    for f in ['(baseline)', *features]:
        vectors = []
        for k in pre:
            vec = np.zeros(len(diagnostics['regressors']))
            for c, share in diagnostics['shares'].items():
                term = diagnostics['event_terms'][(c,k)] if f == '(baseline)' else diagnostics['interaction_terms'][(c,k,f)]
                vec[diagnostics['positions'][term]] = share
            vectors.append(vec)
        blocks[f] = vectors
        r = _wald_contrasts(model,vectors)
        rows.append({'test':'baseline_leads' if f == '(baseline)' else 'heterogeneity_leads',
                     'variable':f, **r})
    all_vectors = [v for block in blocks.values() for v in block]
    rows.append({'test':'full_joint_pretrends','variable':'(all)',
                 **_wald_contrasts(model,all_vectors)})
    return pd.DataFrame(rows)


def _wald_contrasts(model, vectors):
    if not vectors:
        return {'n_restrictions':0,'wald_statistic':np.nan,'p_value':np.nan}
    r = np.vstack(vectors)
    result = model.wald_test(r, scalar=True)
    return {'n_restrictions':len(vectors),
            'wald_statistic':float(np.asarray(result.statistic).item()),
            'p_value':float(np.asarray(result.pvalue).item())}


def run_aggregated_pretrend_tests(models, diagnostics, group_label='cohort_group'):
    out = []
    for name, model in models.items():
        tab = test_aggregated_heterogeneous_pretrends(model,diagnostics[name])
        tab.insert(0,group_label,name)
        out.append(tab)
    return pd.concat(out,ignore_index=True) if out else pd.DataFrame()


def plot_heterogeneous_event_study_by_cohort_group(models, diagnostics,
                                                      variables=None, save_dir=None,
                                                      show=True):
    if save_dir:
        Path(save_dir).mkdir(parents=True,exist_ok=True)
    figures = {}
    for group, model in models.items():
        for f in (variables or diagnostics[group]['survey_columns']):
            safe = lambda s: ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in str(s))
            path = str(Path(save_dir)/f'heterogeneous_group_{safe(group)}_{safe(f)}.png') if save_dir else None
            figures[(group,f)] = plot_aggregated_heterogeneous_event_study(
                model,diagnostics[group],f,title=f'Cohort Group {group}: {f}',
                save_path=path,show=show)
    return figures

__all__ += [
    'run_heterogeneous_event_study_overall',
    'run_heterogeneous_event_study_by_cohort_group',
    'predict_aggregated_event_effects',
    'plot_aggregated_heterogeneous_event_study',
    'test_aggregated_heterogeneous_pretrends',
    'run_aggregated_pretrend_tests',
    'plot_heterogeneous_event_study_by_cohort_group',
]
