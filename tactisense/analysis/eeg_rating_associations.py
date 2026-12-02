"""Report Section 3.11.4: all-data within-person EEG/rating associations."""

from collections import Counter
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
from scipy.stats import false_discovery_control, norm
import scipy
import statsmodels

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.ingestion.eeg_audit import read_csv, write_csv
from tactisense.analysis.eeg_mixed_models import (PLAN as FIT_PLAN, diagnostics, fit_model,
                             load_inputs, residuals)
from tactisense.ingestion.questionnaires import CONDITIONS, DIMENSIONS


FORMULA = 'rating_within + rating_mean + C(object_code, Sum) + C(condition, Sum) + C(gender, Sum)'
PLAN = dict(
    origin='Existing report Section 3.11.4; not preregistered',
    response='Original-scale touch-minus-reference EEG feature',
    fixed_effects=FORMULA, random_effects='Participant intercept only',
    estimation='REML', optimizers=FIT_PLAN['optimizers'], maxiter=1000,
    numerical_guards=FIT_PLAN['covariance_guard'],
    centering='Per participant and rating dimension, all 16 trials across both conditions; within = rating - participant mean',
    primary_test='Two-sided asymptotic normal-Wald test of rating_within coefficient',
    family_size=840, correction='BH .05 and BY .05 on the same complete 840-test family',
    missing='N/A with reason; adjustment input 1 only, not an estimated p-value',
    participant_mean='Adjustment term; pointwise CI, no separate confirmatory test family',
    confidence_intervals='Pointwise 95% normal-Wald; not multiplicity adjusted',
    quality_based_exclusion=False, artifact_correction=False, response_transform=False,
    limitations='Filter-only data, unresolved artifacts, 22 participants, random-intercept-only assumptions, linear equally spaced numeric ratings; association is not causation or prediction',
)


def align_ratings(metadata, rows):
    dimensions = list(DIMENSIONS)
    lookup = {r['trial_id']: r for r in rows}
    expected = {r['trial_id'] for r in metadata}
    if len(lookup) != len(rows) or len(expected) != len(metadata) or set(lookup) != expected:
        raise ValueError('Missing/duplicate rating trial IDs')
    if any(set(r) != {'trial_id', *dimensions} for r in rows):
        raise ValueError('Unexpected rating columns')
    values = np.array([[float(lookup[r['trial_id']][d]) for d in dimensions] for r in metadata])
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 5)) or np.any(values != np.floor(values)):
        raise ValueError('Ratings must be complete integer scores 0-5; no omission')
    return values


def design(metadata, ratings):
    frame = pd.DataFrame(metadata)
    values = np.asarray(ratings, dtype=float)
    if values.shape != (len(frame),) or not np.isfinite(values).all():
        raise ValueError('Invalid rating vector')
    if frame[['participant_id', 'object_code', 'condition', 'gender']].isna().any().any():
        raise ValueError('Missing association metadata')
    for name, levels in FIT_PLAN['coding'].items():
        if not set(frame[name]) <= set(levels):
            raise ValueError('Unknown categorical level')
        frame[name] = pd.Categorical(frame[name], categories=levels, ordered=True)
    groups = frame.groupby('participant_id', observed=True)
    if any(g['gender'].nunique() != 1 for _, g in groups):
        raise ValueError('Inconsistent participant gender')
    frame['rating'] = values
    frame['rating_mean'] = frame.groupby('participant_id', observed=True)['rating'].transform('mean')
    frame['rating_within'] = frame['rating'] - frame['rating_mean']
    matrix = patsy.dmatrix(FORMULA, frame, return_type='dataframe', NA_action='raise')
    x = matrix.to_numpy()
    if x.shape[1] != 12 or np.linalg.matrix_rank(x) != 12:
        raise ValueError('Association design not full rank 12; no model simplification')
    return frame, x, list(matrix.columns)


def adjust(rows):
    if len(rows) != 840 or len({(r['feature'], r['dimension']) for r in rows}) != 840:
        raise ValueError('Expected all 840 unique association positions')
    p = np.array([1. if r['p_raw'] == '' else r['p_raw'] for r in rows])
    bh = false_discovery_control(p, method='bh')
    by = false_discovery_control(p, method='by')
    for r, a, b, value in zip(rows, bh, by, p, strict=True):
        missing = r['p_raw'] == ''
        r.update(family_size=840, adjustment_input=float(value),
                 p_bh='' if missing else float(a), p_by='' if missing else float(b),
                 bh_significant=not missing and bool(a < .05),
                 by_significant=not missing and bool(b < .05))


def run(active, report_path, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError('Association output is not empty; choose a new --output')
    metadata, eeg, features, upstream_path = load_inputs(active)
    upstream = json.loads(upstream_path.read_text(encoding='utf-8'))
    targets_path = upstream_path.parent / 'targets_private.csv'
    if sha(targets_path) != upstream['output_sha256']['targets_private.csv']:
        raise ValueError('Rating snapshot changed')
    ratings = align_ratings(metadata, read_csv(targets_path))
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(PLAN, date=str(date.today()), dataset_summary_sha256=sha(upstream_path),
                    targets_sha256=sha(targets_path), report_sha256=sha(report_path),
                    code_sha256=sha(Path(__file__)), fitter_code_sha256=sha(Path(__file__).with_name('eeg_mixed_models.py')),
                    versions=dict(numpy=np.__version__, scipy=scipy.__version__,
                                  statsmodels=statsmodels.__version__, pandas=pd.__version__, patsy=patsy.__version__))
    (output / 'association_plan.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    tests = []; models = []; coefficients = []; attempts_table = []; centered = []; designs = {}
    covariance_store = np.full((6, 140, 12, 12), np.nan)
    residual_store = np.full((6, 140, 352), np.nan)
    for di, dimension in enumerate(DIMENSIONS):
        design_reason = ''
        try:
            frame, x, names = design(metadata, ratings[:, di])
            designs[dimension] = dict(columns=names, matrix=x.tolist())
            people = frame['participant_id'].to_numpy()
            for i, row in frame.iterrows():
                centered.append(dict(trial_id=metadata[i]['trial_id'], participant_id=row['participant_id'],
                                     dimension=dimension, rating=row['rating'], rating_mean=row['rating_mean'],
                                     rating_within=row['rating_within']))
        except ValueError as error:
            design_reason = str(error)
            designs[dimension] = dict(reason=design_reason)
        for fi, feature in enumerate(features):
            y = eeg[:, fi]
            if design_reason:
                fit = None
                attempts = [dict(optimizer='not_attempted', valid=False, converged=False,
                                 warnings='', reason=design_reason)]
            else:
                fit, attempts = fit_model(y, x, people)
            reason = attempts[-1]['reason']
            model = dict(feature=feature, dimension=dimension, n_trials=352, n_participants=22,
                         status='not_estimable' if fit is None else 'numerically_estimable', reason=reason,
                         optimizer=attempts[-1]['optimizer'], attempt_count=len(attempts),
                         random_intercept_variance='', residual_variance='', log_likelihood='',
                         residual_skew='', residual_excess_kurtosis='', max_abs_standardized_residual='',
                         condition_residual_variance_ratio='', participant_residual_variance_ratio='',
                         diagnostic_flagged=False, diagnostic_flags='')
            for number, attempt in enumerate(attempts, 1):
                attempts_table.append(dict(feature=feature, dimension=dimension, attempt=number, **attempt))
            result = dict(feature=feature, dimension=dimension, estimate='', standard_error='',
                          ci95_lower_pointwise='', ci95_upper_pointwise='', wald_z='', p_raw='',
                          status=model['status'], reason=reason)
            if fit is not None:
                cov = np.asarray(fit.cov_params())[:12, :12]
                covariance_store[di, fi] = cov
                fitted, resid = residuals(fit, x, y, people)
                residual_store[di, fi] = resid
                model.update(diagnostics(fitted, resid, people, frame['condition'].to_numpy()),
                             random_intercept_variance=float(fit.cov_re[0, 0]),
                             residual_variance=float(fit.scale), log_likelihood=float(fit.llf))
                for j, name in enumerate(names):
                    beta = float(fit.fe_params[j]); se = float(np.sqrt(cov[j, j]))
                    lower = float(beta - norm.ppf(.975) * se); upper = float(beta + norm.ppf(.975) * se)
                    coefficients.append(dict(feature=feature, dimension=dimension, coefficient=name,
                                             estimate=beta, standard_error=se,
                                             ci95_lower_pointwise=lower, ci95_upper_pointwise=upper))
                    if name == 'rating_within':
                        result.update(estimate=beta, standard_error=se, ci95_lower_pointwise=lower,
                                      ci95_upper_pointwise=upper, wald_z=beta/se,
                                      p_raw=float(2 * norm.sf(abs(beta/se))))
            result.update(model_diagnostic_flagged=model['diagnostic_flagged'],
                          model_diagnostic_flags=model['diagnostic_flags'])
            models.append(model); tests.append(result)
            if (fi + 1) % 20 == 0:
                print(f'{dimension}: {fi+1}/140 models complete', flush=True)
    adjust(tests)
    tables = {'association_tests.csv': tests, 'model_diagnostics.csv': models,
              'fit_attempts.csv': attempts_table}
    if coefficients: tables['coefficients.csv'] = coefficients
    if centered: tables['centered_ratings_private.csv'] = centered
    for name, rows in tables.items():
        write_csv(output / name, rows, list(rows[0]))
    (output / 'designs_private.json').write_text(json.dumps(designs, indent=2) + '\n', encoding='utf-8')
    np.savez_compressed(output / 'numerical_audit_private.npz', covariance=covariance_store,
                        residuals=residual_store, trial_ids=[r['trial_id'] for r in metadata],
                        features=features, dimensions=list(DIMENSIONS))
    counts = {d: dict(planned=140, estimable=sum(r['p_raw'] != '' for r in tests if r['dimension'] == d),
                     bh_significant=sum(r['bh_significant'] for r in tests if r['dimension'] == d),
                     by_significant=sum(r['by_significant'] for r in tests if r['dimension'] == d)) for d in DIMENSIONS}
    summary = dict(date=str(date.today()), status='numerically_processed_assumption_review_required',
                   planned_models=840, numerically_estimable_models=sum(r['p_raw'] != '' for r in tests),
                   not_estimable_models=sum(r['p_raw'] == '' for r in tests),
                   diagnostic_flagged_models=sum(r['diagnostic_flagged'] for r in models),
                   failure_reasons=dict(Counter(r['reason'] for r in models if r['status'] == 'not_estimable')),
                   counts_by_dimension=counts, trials_per_model=352, participants_per_model=22, excluded_trials=0,
                   bh_significant=sum(r['bh_significant'] for r in tests), by_significant=sum(r['by_significant'] for r in tests),
                   scientifically_validated_inference=False, artifact_free_certification=False, ml_run=False,
                   dataset_summary_sha256=sha(upstream_path),
                   output_sha256={n: sha(output / n) for n in (*tables, 'association_plan.json', 'designs_private.json', 'numerical_audit_private.npz')})
    (output / 'association_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    lines = ['# EEG and feeling-rating associations', '',
             '## In simple words', '',
             'We checked whether a trial rated higher than a person\'s own usual rating also had a different EEG change, accounting for object, condition and gender. All 352 trials from 22 participants were kept.', '',
             f"{summary['numerically_estimable_models']} of 840 planned models were numerically estimable; {summary['not_estimable_models']} remain N/A. N/A means a model failed, not that a recording was deleted.", '',
             f"Conditional corrected counts: BH {summary['bh_significant']}/840; stricter BY {summary['by_significant']}/840. These are not validated brain/feeling findings. {summary['diagnostic_flagged_models']} accepted models have residual warning flags.", '',
             '| Rating | Planned | Estimable | BH < .05 | BY < .05 |',
             '| --- | ---: | ---: | ---: | ---: |']
    for d, c in counts.items():
        lines.append(f"| {d} | 140 | {c['estimable']} | {c['bh_significant']} | {c['by_significant']} |")
    lines += ['', 'All counts use one combined 840-test adjustment family, not six separate families.', '',
              '## Method and interpretation limits', '',
              'The original report Section 3.11.4 specifies a random-intercept REML model with additive categorical object, condition and gender, the within-person rating, and that person\'s mean rating. Means use all 16 trials across both conditions. All participants remain, including any participant with constant ratings, who provides no within-person contrast. Numeric ratings assume a linear, equally spaced relationship.', '',
              'The primary slope is EEG-feature change per one rating point above the person\'s own mean. Positive and negative signs describe association direction, not uniquely identified emotions. Participant-mean coefficients are adjustment terms, not separately tested confirmatory findings. CIs are pointwise, not multiplicity adjusted.', '',
              'The fixed L-BFGS/BFGS fallback and numerical guards are reused unchanged from the corrected factorial implementation. Rank-deficient models are not simplified; failures remain N/A. Their adjustment positions use 1 only for BH/BY calculation. Full accepted coefficient tables and numerical audits are saved; failed coefficients are N/A through the complete model/test tables.', '',
              'Filtering did not remove or validate artifacts. Diagnostic flags, 22 independent participants, common residual variance, normality and conditional independence assumptions limit the uncertainty estimates. Earlier factorial sensitivity showed method dependence; that secondary check was NOT run for these new association models. BY corrects multiplicity dependence, not bad signals, model assumptions or small-sample error. Generated residual audits do not constitute full visual review.', '',
              'No EEG-rating prediction, causation, emotion-specific brain activity or absence/equivalence claim follows from these outputs. No ML ran. Condition also combines eye state and block order. No raw data, prior outputs or questionnaire results changed.', '',
              '- [All 840 tests, including N/A positions](association_tests.csv)',
              '- [Numerical status and residual warnings](model_diagnostics.csv)',
              '- [Optimizer attempts](fit_attempts.csv)',
              '- [Frozen method settings](association_plan.json)',
              '- [Summary and output hashes](association_summary.json)', '',
              'Implementation reference: [statsmodels REML fitting](https://www.statsmodels.org/stable/generated/statsmodels.regression.mixed_linear_model.MixedLM.fit.html).', '']
    (output / 'ASSOCIATION_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'output_sha256'}, indent=2))
    return 0
