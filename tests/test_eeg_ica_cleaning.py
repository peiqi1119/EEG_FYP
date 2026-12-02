"""Synthetic checks for the separate ICA candidate experiment, not artifact truth."""

from copy import deepcopy
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

import numpy as np

from tactisense.ingestion.eeg_audit import EEG_CHANNELS
from tactisense.preprocessing.eeg_pilot import filter_recording
from tactisense.preprocessing.eeg_ica_cleaning import (
    FS, PLAN, agree_components, check_arrays, clean_trial, energy_check,
    fit_infomax, infomax_termination, observe_infomax_termination,
    make_raw, probabilities, run, safe_child, select_pilot,
)


def scores(count, artifacts=1):
    values = np.zeros((count, 7))
    values[:, 0] = 1
    values[:artifacts, 0] = .05
    values[:artifacts, 2] = .95
    return values


class FakeICA:
    def __init__(self, factor=.8):
        self.factor = factor

    def apply(self, raw, exclude, **kwargs):
        if exclude:
            raw.apply_function(lambda x: x*self.factor, picks='eeg', channel_wise=False, verbose='ERROR')
        return raw


def fake_fitter(raw, rank, seed, labeler=None, factor=.8, artifacts=1):
    good = [name for name in raw.ch_names if name not in raw.info['bads']]
    return dict(ica=FakeICA(factor), sources=raw.get_data(picks=good)[:rank].T,
                scores=scores(rank, artifacts),
                audit=dict(seed=seed, iterations=10, numerical_checks_passed=True,
                           reconstruction_max_abs_uv=0., warnings=[]))


class ICACleaningTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.random.default_rng(81).normal(size=(14, 2560))*12
        self.filtered = filter_recording(self.raw)
        self.bounds = [128, 640, 1920]

    def test_fixed_plan_preserves_bands_independent_records_and_no_promotion(self):
        self.assertEqual(PLAN['filter_hz'], [1, 45])
        self.assertEqual(PLAN['seeds'], [42, 2026])
        self.assertEqual(PLAN['removable_labels'], ['eye blink', 'muscle artifact'])
        for key in ('targets_loaded', 'model_training', 'app_changed', 'scientific_artifact_validation'):
            self.assertFalse(PLAN[key])
        self.assertEqual(PLAN['excluded_trials'], 0)

    def test_shape_finite_integer_bounds_and_minimum_duration_guards(self):
        for raw, filtered, bounds in (
            (self.raw[:13], self.filtered[:13], self.bounds),
            (self.raw, self.filtered[:, :-1], self.bounds),
            (self.raw*np.nan, self.filtered, self.bounds),
            (self.raw, self.filtered, [128., 640, 1920]),
            (self.raw, self.filtered, [128, 400, 1920]),
            (self.raw, self.filtered, [128, 640, 2600]),
        ):
            with self.assertRaises(ValueError):
                check_arrays(raw, filtered, bounds)

    def test_filtered_metadata_units_and_template_geometry(self):
        raw = make_raw(self.filtered)
        np.testing.assert_allclose(raw.get_data()*1e6, self.filtered, atol=1e-12)
        self.assertEqual(raw.ch_names, list(EEG_CHANNELS))
        self.assertEqual(raw.info['sfreq'], 128)
        self.assertEqual((raw.info['highpass'], raw.info['lowpass']), (1, 45))
        self.assertIsNotNone(raw.get_montage())

    def test_probabilities_reject_wrong_shape_range_sum_and_nonfinite(self):
        good = scores(3)
        for bad in (good[:, :6], good*np.nan, good*2, -good, np.zeros_like(good)):
            with self.assertRaises(ValueError):
                probabilities(bad, 3)

    def test_agreement_requires_label_score_and_same_sample_repeatability(self):
        left, right = scores(4, 2), scores(4, 2)
        selected, rows = agree_components(left, right, [1, .89, 1, 1])
        self.assertEqual(selected, [0])
        self.assertFalse(rows[1]['removal_candidate'])
        right[0] = [1, 0, 0, 0, 0, 0, 0]
        self.assertEqual(agree_components(left, right, [1]*4)[0], [1])

    def test_brain_other_heart_line_and_channel_noise_never_auto_removed(self):
        values = np.eye(7)
        selected, _ = agree_components(values, values, np.ones(7))
        self.assertEqual(selected, [1, 2])

    def test_exact_threshold_and_low_scores(self):
        values = scores(2, 2)
        values[0] = [.1, 0, .9, 0, 0, 0, 0]
        values[1] = [.10001, 0, .89999, 0, 0, 0, 0]
        self.assertEqual(agree_components(values, values, [.9, 1])[0], [0])
        for correlation in ([np.nan, 1], [-.1, 1], [1.1, 1], [1]):
            with self.assertRaises(ValueError):
                agree_components(values, values, correlation)

    def test_ocular_policy_keeps_muscle_and_does_not_mutate_default(self):
        values = np.eye(7)
        self.assertEqual(agree_components(values, values, np.ones(7),
                                          removable_labels=('eye blink',))[0], [2])
        self.assertEqual(agree_components(values, values, np.ones(7))[0], [1, 2])
        for policy in ((), ('brain',), ('eye blink', 'other')):
            with self.assertRaises(ValueError):
                agree_components(values, values, np.ones(7), removable_labels=policy)
            with self.assertRaises(ValueError):
                clean_trial(self.raw, self.filtered, self.bounds, removable_labels=policy)

    def test_ocular_policy_muscle_only_fit_is_exact_car_fallback(self):
        def fitter(*args, **kwargs):
            result = fake_fitter(*args, **kwargs)
            result['scores'][:, [1, 2]] = result['scores'][:, [2, 1]]
            return result
        result = clean_trial(self.raw, self.filtered, self.bounds, fitter=fitter,
                             removable_labels=('eye blink',), interpolate=False)
        self.assertEqual(result['audit']['applied_components'], [])
        self.assertEqual(result['audit']['status'], 'car_only_no_agreed_artifact')
        self.assertEqual(result['audit']['removable_labels'], ['eye blink'])
        np.testing.assert_array_equal(result['candidate_uv'], result['referenced_uv'])

    def test_ocular_experiment_disables_flat_channel_interpolation(self):
        raw = self.raw.copy()
        raw[0] = 0
        result = clean_trial(raw, filter_recording(raw), self.bounds, fitter=fake_fitter,
                             removable_labels=('eye blink',), interpolate=False)
        self.assertEqual(result['audit']['bad_channels'], ['AF3'])
        self.assertEqual(result['audit']['interpolated_channels'], [])
        self.assertFalse(result['audit']['interpolation_enabled'])

    def test_candidate_preserves_all_samples_timing_and_inputs(self):
        raw_before, filtered_before = self.raw.copy(), self.filtered.copy()
        result = clean_trial(self.raw, self.filtered, self.bounds, fitter=fake_fitter)
        audit = result['audit']
        self.assertEqual(audit['status'], 'ica_candidate_experimental')
        self.assertEqual(audit['applied_components'], [0])
        self.assertEqual(audit['sample_origin'], 128)
        self.assertEqual((audit['touch_start_sample'], audit['touch_end_sample']), (640, 1920))
        self.assertEqual(result['candidate_uv'].shape, (14, 1792))
        self.assertEqual(audit['fitted_rank'], 13)
        np.testing.assert_allclose(result['referenced_uv'].mean(axis=0), 0, atol=1e-12)
        np.testing.assert_array_equal(self.raw, raw_before)
        np.testing.assert_array_equal(self.filtered, filtered_before)

    def test_no_agreed_artifact_is_car_only_not_repaired_success(self):
        fitter = lambda *args, **kwargs: fake_fitter(*args, **kwargs, artifacts=0)
        result = clean_trial(self.raw, self.filtered, self.bounds, fitter=fitter)
        self.assertEqual(result['audit']['status'], 'car_only_no_agreed_artifact')
        self.assertEqual(result['audit']['applied_components'], [])
        np.testing.assert_allclose(result['candidate_uv'], result['referenced_uv'], atol=1e-12)

    def test_iteration_limit_keeps_fallback_and_explicit_reason(self):
        def fitter(*args, **kwargs):
            result = fake_fitter(*args, **kwargs)
            result['audit']['numerical_checks_passed'] = False
            return result
        result = clean_trial(self.raw, self.filtered, self.bounds, fitter=fitter)
        self.assertEqual(result['audit']['status'], 'car_only_unresolved')
        self.assertIn('iteration limit', result['audit']['reason'])
        self.assertEqual(len(result['audit']['fits']), 2)
        np.testing.assert_allclose(result['candidate_uv'], result['referenced_uv'])

    def test_second_fit_failure_is_retained_not_silently_accepted(self):
        def fitter(raw, rank, seed, **kwargs):
            if seed == 2026:
                raise RuntimeError('synthetic fit failure')
            return fake_fitter(raw, rank, seed, **kwargs)
        result = clean_trial(self.raw, self.filtered, self.bounds, fitter=fitter)
        self.assertEqual(result['audit']['applied_components'], [])
        self.assertIn('synthetic fit failure', result['audit']['reason'])

    def test_removal_count_guard_does_not_arbitrarily_select_best_candidates(self):
        fitter = lambda *args, **kwargs: fake_fitter(*args, **kwargs, artifacts=4)
        result = clean_trial(self.raw, self.filtered, self.bounds, fitter=fitter)
        self.assertEqual(result['audit']['candidate_components'], [0, 1, 2, 3])
        self.assertEqual(result['audit']['applied_components'], [])
        self.assertIn('Too many', result['audit']['reason'])

    def test_energy_guard_reverts_candidate(self):
        fitter = lambda *args, **kwargs: fake_fitter(*args, **kwargs, factor=.1)
        result = clean_trial(self.raw, self.filtered, self.bounds, fitter=fitter)
        self.assertFalse(result['audit']['energy_check']['numerical_guard_passed'])
        self.assertEqual(result['audit']['applied_components'], [])
        np.testing.assert_allclose(result['candidate_uv'], result['referenced_uv'])

    def test_energy_check_uses_centered_energy_and_does_not_claim_artifact_accuracy(self):
        result = energy_check(self.filtered, self.filtered*.8+100)
        self.assertAlmostEqual(result['remaining_energy_ratio'], .64)
        self.assertAlmostEqual(result['removed_signal_energy_fraction'], .04)
        self.assertTrue(result['numerical_guard_passed'])
        with self.assertRaises(ValueError):
            energy_check(np.ones((14, 100)), np.ones((14, 100)))

    def test_more_than_two_exact_flat_channels_skip_reference_and_ica(self):
        raw = self.raw.copy()
        raw[:3] = 0
        with patch('tactisense.preprocessing.eeg_ica_cleaning.fit_infomax') as fit:
            result = clean_trial(raw, filter_recording(raw), self.bounds)
        fit.assert_not_called()
        self.assertEqual(result['audit']['status'], 'filter_only_unresolved')
        np.testing.assert_array_equal(result['candidate_uv'], result['filtered_uv'])

    def test_single_flat_channel_interpolated_only_after_usable_ica(self):
        raw = self.raw.copy()
        raw[0] = 0
        result = clean_trial(raw, filter_recording(raw), self.bounds, fitter=fake_fitter)
        self.assertEqual(result['audit']['bad_channels'], ['AF3'])
        self.assertEqual(result['audit']['interpolated_channels'], ['AF3'])
        self.assertEqual(result['audit']['fitted_rank'], 12)
        self.assertGreater(np.ptp(result['candidate_uv'][0]), 0)
        np.testing.assert_allclose(result['candidate_uv'].mean(axis=0), 0, atol=1e-12)

    def test_pilot_selection_is_deterministic_and_outcome_blind(self):
        rows = [dict(participant_id=f'P{p:03d}', condition=condition, trial_position=trial, fear=0)
                for p in range(1, 23) for condition in ('blindfolded', 'eyes_open') for trial in range(1, 9)]
        selected = select_pilot(list(reversed(rows)))
        self.assertEqual(len(selected), 8)
        self.assertEqual(sorted({r['participant_id'] for r in selected}), ['P001', 'P008', 'P015', 'P022'])
        self.assertEqual({r['trial_position'] for r in selected}, {1})
        changed = deepcopy(rows)
        for row in changed:
            row['fear'] = 999
        self.assertEqual([(r['participant_id'], r['condition']) for r in selected],
                         [(r['participant_id'], r['condition']) for r in select_pilot(changed)])

    def test_path_escape_and_nonempty_output_are_rejected_without_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(ValueError):
                safe_child(root, '../escape')
            with self.assertRaises(ValueError):
                run(root, root/'outside')
            output = root/'data/derived/test_run'
            output.mkdir(parents=True)
            (output/'keep.txt').write_text('keep', encoding='utf-8')
            with self.assertRaises(ValueError):
                run(root, output)
            self.assertEqual((output/'keep.txt').read_text(encoding='utf-8'), 'keep')

    def test_real_infomax_fit_has_finite_reconstruction_and_explicit_iteration_status(self):
        rng = np.random.default_rng(53)
        sources = rng.laplace(size=(3, 2048))
        mixing = rng.normal(size=(14, 3))
        raw = make_raw(mixing@sources*10)
        raw.set_eeg_reference('average', projection=False, verbose='ERROR')
        result = fit_infomax(raw, 3, 42, labeler=lambda inst, ica: scores(3, 0), max_iter=50)
        self.assertEqual(result['sources'].shape, (2048, 3))
        self.assertLess(result['audit']['reconstruction_max_abs_uv'], 1e-7)
        self.assertEqual(result['audit']['numerical_checks_passed'], result['audit']['termination']['criterion_met'])
        self.assertTrue(np.isfinite(result['sources']).all())

    def test_variance_profile_preserves_unmodeled_pca_dimensions_on_reconstruction(self):
        rng = np.random.default_rng(55)
        sources = rng.laplace(size=(3, 2048))*np.array([10., 3., .01])[:, None]
        raw = make_raw(rng.normal(size=(14, 3))@sources)
        raw.set_eeg_reference('average', projection=False, verbose='ERROR')
        labeler = lambda inst, ica: scores(int(ica.n_components_), 0)
        result = fit_infomax(raw, .99, 42, labeler=labeler, max_iter=50)
        self.assertEqual(result['audit']['components'], 2)
        self.assertLess(result['audit']['reconstruction_max_abs_uv'], 1e-7)
        # Excluding no ICA components must not discard the lower-variance third source.
        full = result['ica'].apply(raw.copy(), exclude=[], verbose='ERROR').get_data()
        np.testing.assert_allclose(full, raw.get_data(), rtol=1e-8, atol=1e-12)

    def test_variance_profile_requests_fraction_not_fixed_all_component_rank(self):
        requests = []
        def fitter(raw, components, seed, **kwargs):
            requests.append(components)
            return fake_fitter(raw, 6, seed, **kwargs, artifacts=0)
        result = clean_trial(self.raw, self.filtered, self.bounds, fitter=fitter, profile='variance99')
        self.assertEqual(requests, [.99, .99])
        self.assertEqual(result['audit']['profile'], 'variance99')
        self.assertEqual(result['audit']['fitted_components'], 6)
        self.assertEqual(result['audit']['status'], 'car_only_no_agreed_artifact')
        with self.assertRaises(ValueError):
            clean_trial(self.raw, self.filtered, self.bounds, profile='unknown')

    def test_interpolation_failure_restores_car_and_removes_applied_component_claim(self):
        raw = self.raw.copy()
        raw[0] = 0
        with patch('mne.io.BaseRaw.interpolate_bads', side_effect=RuntimeError('synthetic geometry failure')):
            result = clean_trial(raw, filter_recording(raw), self.bounds, fitter=fake_fitter)
        self.assertEqual(result['audit']['status'], 'car_only_unresolved')
        self.assertEqual(result['audit']['applied_components'], [])
        self.assertEqual(result['audit']['interpolated_channels'], [])
        self.assertIn('geometry failure', result['audit']['reason'])
        np.testing.assert_allclose(result['candidate_uv'], result['referenced_uv'])

    def test_returned_counter_at_limit_can_mean_successful_weight_change_stop(self):
        from mne.preprocessing import infomax
        with observe_infomax_termination() as observed:
            _, reported = infomax(np.random.default_rng(12).laplace(size=(300, 2)),
                                 max_iter=50, w_change=1e99, random_state=42,
                                 return_n_iter=True, verbose=False)
        self.assertEqual(reported, 50)
        self.assertEqual(len(observed), 1)
        self.assertTrue(observed[0]['criterion_met'])
        self.assertEqual(observed[0]['reason'], 'weight_change_threshold')
        self.assertFalse(observed[0]['counter_is_convergence_indicator'])

    def test_fit_does_not_reject_early_stop_merely_because_reported_counter_is_limit(self):
        raw = make_raw(self.filtered[:, :1024])
        raw.set_eeg_reference('average', projection=False, verbose='ERROR')
        result = fit_infomax(raw, 3, 42, max_iter=50, w_change=1e99,
                             labeler=lambda inst, ica: scores(int(ica.n_components_), 0))
        self.assertEqual(result['audit']['iterations'], 50)
        self.assertTrue(result['audit']['numerical_checks_passed'])
        self.assertIsNotNone(result['scores'])

    def test_actual_limit_is_not_misreported_as_convergence(self):
        state = dict(step=1000, change=1e-5, w_change=1e-12,
                     count_small_angle=2, n_small_angle=20)
        self.assertFalse(infomax_termination(state)['criterion_met'])
        self.assertEqual(infomax_termination(state)['reason'], 'iteration_limit_or_unresolved')
        state.update(step=57, count_small_angle=21)
        self.assertEqual(infomax_termination(state)['reason'], 'small_angle_criterion')
        state.update(change=np.nan)
        self.assertFalse(infomax_termination(state)['criterion_met'])

    def test_observer_restores_trace_after_optimizer_exception(self):
        previous = sys.gettrace()
        with self.assertRaises(RuntimeError):
            with observe_infomax_termination():
                raise RuntimeError('synthetic error')
        self.assertIs(sys.gettrace(), previous)
        with self.assertRaises(ValueError):
            infomax_termination({})

    def test_observer_never_replaces_existing_debugger_trace(self):
        previous = sys.gettrace()
        dummy = lambda *args: dummy
        try:
            sys.settrace(dummy)
            with self.assertRaises(RuntimeError):
                with observe_infomax_termination():
                    pass
            self.assertIs(sys.gettrace(), dummy)
        finally:
            sys.settrace(previous)


if __name__ == '__main__':
    unittest.main()
