"""Pilot-only reproducible amplitude flags, never completed reviews or exclusions."""

import hashlib
import json
from pathlib import Path

import numpy as np

from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv
from tactisense.preprocessing.eeg_review import usable_intervals

FS = 128
THRESHOLDS_UV = (100, 150, 200)
PADDING_SAMPLES = (0, 64)


def window_bounds(start, stop, width=256, hop=128):
    """Cover a period, including its trailing edge, without crossing its bounds."""
    if not 0 <= start < stop or width < 1 or not 1 <= hop <= width:
        raise ValueError("Invalid window bounds/width/hop")
    if stop - start <= width:
        return [(start, stop)]
    starts = list(range(start, stop - width + 1, hop))
    if starts[-1] != stop - width:
        starts.append(stop - width)
    return [(a, a + width) for a in starts]


def measure_windows(signal_uv, periods):
    values = np.asarray(signal_uv)
    if values.ndim != 2 or values.shape[0] != 14 or not np.isfinite(values).all():
        raise ValueError("Expected 14 finite EEG channels in microvolts")
    measurements = []
    for period, (start, stop) in periods.items():
        if not 0 <= start < stop <= values.shape[1]:
            raise ValueError("Period outside signal")
        for a, b in window_bounds(start, stop):
            ranges = np.ptp(values[:, a:b], axis=1)
            for channel, amplitude in zip(EEG_CHANNELS, ranges):
                measurements.append(dict(period=period, channel=channel, start_sample=a,
                                         stop_sample=b, peak_to_peak_uv=float(amplitude)))
    return measurements


def scenario(measurements, periods, threshold_uv, padding_samples=0):
    if not np.isfinite(threshold_uv) or threshold_uv <= 0 or padding_samples < 0:
        raise ValueError("Invalid threshold or padding")
    # Any required channel flags the common time. Padding can cross period boundaries.
    flags = [m for m in measurements if m["peak_to_peak_uv"] > threshold_uv]
    bad = [(m["start_sample"] - padding_samples, m["stop_sample"] + padding_samples) for m in flags]
    result = dict(threshold_uv=threshold_uv, padding_seconds=padding_samples / FS,
                  flagged_channel_windows=len(flags), review_status="not_reviewed",
                  automatic_exclusion=False)
    for name, (start, stop) in periods.items():
        intervals = usable_intervals(start, stop, bad)
        result[f"{name}_unflagged_counted_seconds"] = sum(b-a for a,b in intervals) / FS
    # Duration-only counterfactual; deliberately not an eligibility/rejection field.
    result["both_duration_checks_only"] = (result["reference_unflagged_counted_seconds"] >= 3
                                           and result["touch_unflagged_counted_seconds"] >= 6)
    return result


def run(pilot, timing_path, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Screening output is not empty; choose a new --output")
    summary = json.loads((pilot / "pilot_summary.json").read_text(encoding="utf-8"))
    timing_hash = hashlib.sha256(timing_path.read_bytes()).hexdigest()
    if summary["timing_manifest_sha256"] != timing_hash:
        raise ValueError("Pilot and timing manifest differ")
    timing_rows = read_csv(timing_path)
    timing = {f"{r['participant_id']}_{r['condition']}_T{int(r['trial_position']):02d}_{r['object_code']}": r
              for r in timing_rows}
    if len(timing) != len(timing_rows):
        raise ValueError("Duplicate timing IDs")
    cases = read_csv(pilot / "pilot_cases_private.csv")
    if not cases or len({r["trial_id"] for r in cases}) != len(cases):
        raise ValueError("Missing/duplicate pilot IDs")
    if len(cases) != summary["completed_trials"]:
        raise ValueError("Pilot manifest/count mismatch")
    measurements, scenarios, sources = [], [], []
    for case in cases:
        identifier = case["trial_id"]
        current = timing[identifier]
        if current["sha256"] != case["sha256"]:
            raise ValueError("Pilot and timing source hashes differ")
        signal_path = pilot / "signals" / f"{identifier}.npz"
        with np.load(signal_path, allow_pickle=False) as data:
            if float(data["sample_rate_hz"]) != FS or data["channel_names"].tolist() != list(EEG_CHANNELS):
                raise ValueError("Unexpected pilot sampling/channel order")
            bounds = {}
            for key in ("reference_start_sample", "touch_start_sample", "touch_end_sample"):
                bounds[key] = int(case[key])
                if int(data[key]) != bounds[key] or int(current[key]) != bounds[key]:
                    raise ValueError("Saved pilot/timing sample bounds differ")
            values = data["filtered_uv"]
            if values.shape != (14, int(case["record_samples"])):
                raise ValueError("Unexpected pilot signal shape")
            periods = dict(reference=(bounds["reference_start_sample"], bounds["touch_start_sample"]),
                           touch=(bounds["touch_start_sample"], bounds["touch_end_sample"]))
            trial_measurements = measure_windows(values, periods)
        measurements.extend(dict(trial_id=identifier, **m) for m in trial_measurements)
        for limit in THRESHOLDS_UV:
            for padding in PADDING_SAMPLES:
                scenarios.append(dict(trial_id=identifier, timing_source=case["timing_source"],
                                      **scenario(trial_measurements, periods, limit, padding)))
        sources.append(dict(trial_id=identifier, raw_source_sha256=case["sha256"],
                            signals_sha256=hashlib.sha256(signal_path.read_bytes()).hexdigest()))
    aggregates = []
    for limit in THRESHOLDS_UV:
        for padding in PADDING_SAMPLES:
            rows = [r for r in scenarios if r["threshold_uv"] == limit and r["padding_seconds"] == padding/FS]
            aggregates.append(dict(threshold_uv=limit, padding_seconds=padding/FS,
                                   trials_with_amplitude_flags=sum(r["flagged_channel_windows"] > 0 for r in rows),
                                   duration_checks_met_only=sum(r["both_duration_checks_only"] for r in rows)))
    result = dict(pilot_trials=len(cases), automatically_excluded_trials=0, completed_reviews=0,
                  final_protocol=False, detector="Filtered peak-to-peak amplitude only; flags are NOT artifact labels",
                  parameters=dict(sample_rate_hz=FS, width_samples=256, hop_samples=128,
                                  thresholds_uv=THRESHOLDS_UV, padding_samples=PADDING_SAMPLES,
                                  comparison="strictly greater than threshold", threshold_selected=False),
                  timing_manifest_sha256=timing_hash,
                  pilot_manifest_sha256=hashlib.sha256((pilot/"pilot_cases_private.csv").read_bytes()).hexdigest(),
                  pilot_summary_sha256=hashlib.sha256((pilot/"pilot_summary.json").read_bytes()).hexdigest(),
                  sources=sources, scenarios=aggregates)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "window_metrics_private.csv", measurements, list(measurements[0]))
    write_csv(output / "scenario_durations_private.csv", scenarios, list(scenarios[0]))
    (output / "screening_summary.json").write_text(json.dumps(result, indent=2)+"\n",encoding="utf-8")
    report = ["# Pilot automated amplitude screening — exploratory only", "",
              "No threshold selected, completed reviews, or automatic exclusions. Raw data unchanged.", "",
              "Uses existing pilot-filtered EEG, not new filtering. Each reference/touch period is scanned separately",
              "in 2 s windows with 1 s hops, adding a final end-aligned window to cover the tail. Shorter periods",
              "use their actual available length. Windows do not cross the reference/touch boundary. Any required",
              "channel exceeding the amplitude limit flags the whole window; optional padding can cross the boundary.", "",
              "The 100/150/200 microvolt limits and 0/0.5 s padding were specified before this run as illustrative",
              "sensitivity scenarios, not validated defaults. No scenario is selected by retention counts or ratings.", "",
              "| Limit (µV) | Padding each side (s) | Trials with amplitude flags | Both proposed duration checks met only |",
              "| --- | --- | --- | --- |"]
    report += [f"| {r['threshold_uv']} | {r['padding_seconds']} | {r['trials_with_amplitude_flags']} | {r['duration_checks_met_only']} |" for r in aggregates]
    report += ["", "Counts are NOT rejected/accepted or artifact-free trials. This selected pilot is not representative",
               "of all 352 trials. Unflagged means only below this detector's limit, not clean. Counted seconds use",
               "the provisional ≥2 s continuous-span and ≥3 s reference/≥6 s touch rules; never join across gaps.", "",
               "Limitations: amplitude alone can miss low-amplitude or repetitive artifacts, while flagging physiological",
               "activity. Filtering can conceal slow shifts/plateaus; raw/filtered visual drafts remain separate evidence.",
               "A flagged window is a coarse suspect range, not a precise artifact onset/offset. Fixed padding does not",
               "guarantee removal of filter spreading. No channel interpolation, ICA, or validated flat/saturation detector is added.", "",
               "The official review page and draft intervals are not modified. Thresholds/rules are not frozen.", "",
               "Method reference: [MNE amplitude rejection documentation](https://mne.tools/stable/auto_tutorials/preprocessing/20_rejecting_bad_data.html)",
               "supports peak-to-peak screening and stresses dataset/hardware dependence; it does not validate our scenario settings.", "",
               "[Window/channel measurements](window_metrics_private.csv) · [Conditional duration scenarios](scenario_durations_private.csv)",
               "· [Input hashes, parameters and aggregates](screening_summary.json)", ""]
    (output / "SCREENING_REPORT.md").write_text("\n".join(report),encoding="utf-8")
    print(json.dumps(dict(pilot_trials=len(cases),automatically_excluded_trials=0,scenarios=aggregates),indent=2))
    return 0
