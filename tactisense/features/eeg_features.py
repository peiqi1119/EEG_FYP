"""Reproducible spectral features for the explicit all-collected-trials policy."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import welch, windows

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv

FS = 128
BANDS = (("delta", 1, 4), ("theta", 4, 8), ("alpha", 8, 13),
         ("beta", 13, 30), ("gamma", 30, 45))
FEATURES = [f"{channel}_{band}_{power}" for channel in EEG_CHANNELS
            for band, _, _ in BANDS for power in ("absolute", "relative")]
CONFIG = dict(sample_rate_hz=128, window="periodic Hann", nperseg=256,
              noverlap=128, nfft=256, detrend="constant", scaling="density",
              return_onesided=True, average="mean", frequency_step_hz=0.5,
              interval_combination="Welch-window-count weighted; never concatenate gaps",
              integration="trapezoidal, shared band endpoints", relative_denominator_hz=[1, 45],
              bands={name: [low, high] for name, low, high in BANDS},
              input_units="microvolts", absolute_units="microvolts squared",
              relative_units="fraction", primary="touch minus reference")


def period_psd(data, intervals):
    """Average independent interval PSDs by their number of Welch windows."""
    data = np.asarray(data)
    if data.ndim != 2 or data.shape[0] != 14 or not np.isfinite(data).all():
        raise ValueError("Expected finite 14-channel microvolt data")
    total = 0
    weighted = None
    previous_end = -1
    if not intervals:
        raise ValueError("No analysis intervals")
    for bounds in intervals:
        if len(bounds) != 2 or any(type(v) is not int for v in bounds):
            raise ValueError("Intervals must use integer sample bounds")
        start, end = bounds
        if not 0 <= start < end <= data.shape[1] or start < previous_end:
            raise ValueError("Invalid, overlapping or unsorted intervals")
        previous_end = end
        if end - start < 256:
            raise ValueError("Interval shorter than one Welch window; no silent omission")
        count = 1 + (end - start - 256) // 128
        frequencies, density = welch(data[:, start:end], fs=FS,
            window=windows.hann(256, sym=False), nperseg=256, noverlap=128,
            nfft=256, detrend="constant", return_onesided=True, scaling="density", average="mean", axis=-1)
        weighted = density * count if weighted is None else weighted + density * count
        total += count
    return frequencies, weighted / total, total


def band_features(frequencies, density):
    if density.shape != (14, 129) or not np.array_equal(frequencies, np.arange(129) * .5):
        raise ValueError("Unexpected PSD dimensions/frequency grid")
    if not np.isfinite(density).all() or np.any(density < 0):
        raise ValueError("Invalid power spectral density")
    def integrate(low, high):
        mask = (frequencies >= low) & (frequencies <= high)
        return np.trapezoid(density[:, mask], frequencies[mask], axis=-1)
    denominator = integrate(1, 45)
    if np.any(denominator <= 0) or not np.isfinite(denominator).all():
        raise ValueError("Non-positive total power; do not invent or impute features")
    powers = np.stack([integrate(low, high) for _, low, high in BANDS], axis=1)
    relative = powers / denominator[:, None]
    if not np.allclose(relative.sum(axis=1), 1, rtol=1e-12, atol=1e-12):
        raise ValueError("Band integration does not partition 1-45 Hz")
    values = np.stack([powers, relative], axis=-1).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite features")
    return values


def run(active, output, expected_trials=352):
    active, output = Path(active), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Feature output is not empty; choose a new --output")
    pointer = json.loads(active.read_text(encoding="utf-8"))
    if pointer["active_policy_id"] != "all_collected_trials_v1" or pointer["quality_flags_exclude_trials"]:
        raise ValueError("Expected the explicit all-collected-trials policy")
    manifest = active.parent / pointer["all_trials_manifest"]
    intervals_path = active.parent / pointer["intervals"]
    for path, key in ((manifest, "all_trials_sha256"), (intervals_path, "intervals_sha256")):
        if sha(path) != pointer[key]:
            raise ValueError("Active analysis provenance changed")
    rows = read_csv(manifest)
    interval_rows = json.loads(intervals_path.read_text(encoding="utf-8"))
    intervals = {row["trial_id"]: row for row in interval_rows}
    ids = {row["trial_id"] for row in rows}
    if len(rows) != expected_trials or len(ids) != len(rows) or len(interval_rows) != len(intervals) or set(intervals) != ids:
        raise ValueError("Missing/duplicate trial IDs")
    if expected_trials == 352:
        participants = {row["participant_id"] for row in rows}
        cells = {(r["participant_id"], r["condition"], r["object_code"]) for r in rows}
        if len(participants) != 22 or cells != {(p, c, f"O{n:02d}") for p in participants
                for c in ("blindfolded", "eyes_open") for n in range(1, 9)}:
            raise ValueError("Incomplete study coverage")
    feature_rows = []
    metadata = []
    for row in rows:
        identifier = row["trial_id"]
        spans = intervals[identifier]
        a, b, c = (int(row[k]) for k in ("reference_start_sample", "touch_start_sample", "touch_end_sample"))
        expected = dict(reference=[[a, b]], touch=[[b, c]])
        if (row["included_for_all_data_analysis"] != "True" or spans["artifact_mask_applied"]
            or spans["sample_rate_hz"] != FS or spans["selected_intervals_samples"] != expected
            or spans["filtered_sha256"] != row["filtered_sha256"] or spans["filtered_file"] != row["filtered_file"]):
            raise ValueError(f"All-data bounds/provenance differ: {identifier}")
        signal = manifest.parent / row["filtered_file"]
        if sha(signal) != row["filtered_sha256"]:
            raise ValueError(f"Filtered source changed: {identifier}")
        with np.load(signal, allow_pickle=False) as saved:
            if saved["channel_names"].tolist() != list(EEG_CHANNELS) or float(saved["sample_rate_hz"]) != FS:
                raise ValueError(f"Channel order/sample rate differs: {identifier}")
            for key in ("reference_start_sample", "touch_start_sample", "touch_end_sample"):
                if int(saved[key]) != int(row[key]):
                    raise ValueError(f"Saved timing differs: {identifier}")
            if str(saved["raw_source_sha256"].item()) != row["source_sha256"]:
                raise ValueError(f"Raw-source provenance differs: {identifier}")
            results = {}
            counts = {}
            for period in ("reference", "touch"):
                f, density, counts[period] = period_psd(saved["filtered_uv"], expected[period])
                results[period] = band_features(f, density)
        results["delta"] = results["touch"] - results["reference"]
        if not np.isfinite(results["delta"]).all():
            raise ValueError(f"Non-finite difference: {identifier}")
        values = dict(trial_id=identifier)
        for period in ("reference", "touch", "delta"):
            values.update({f"{period}_{key}": float(value) for key, value in zip(FEATURES, results[period], strict=True)})
        feature_rows.append(values)
        metadata.append(dict(row, reference_welch_windows=counts["reference"], touch_welch_windows=counts["touch"]))
    # Only export after every trial succeeds. No silent exclusion or partial success.
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "features_private.csv", feature_rows, list(feature_rows[0]))
    write_csv(output / "metadata_private.csv", metadata, list(metadata[0]))
    schema = dict(config=CONFIG, numpy_version=np.__version__, scipy_version=scipy.__version__,
                  primary_predictor_columns=[f"delta_{name}" for name in FEATURES],
                  reference_columns=[f"reference_{name}" for name in FEATURES],
                  touch_columns=[f"touch_{name}" for name in FEATURES],
                  identifier_column="trial_id", metadata_are_predictors=False,
                  delta_relative_units="fraction-point difference", ratings_joined=False)
    (output / "feature_schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    summary = dict(status="features_complete", trials=len(rows), participants=len({r["participant_id"] for r in rows}),
                   condition_counts=dict(Counter(r["condition"] for r in rows)), excluded_trials=0,
                   features_per_period=140, primary_difference_features=140, finite_feature_values=len(rows)*420,
                   quality_flags_exclude_trials=False, artifact_free_certification=False,
                   ratings_joined=False, statistics_run=False, ml_run=False,
                   all_trials_sha256=sha(manifest), intervals_sha256=sha(intervals_path),
                   features_sha256=sha(output / "features_private.csv"),
                   metadata_sha256=sha(output / "metadata_private.csv"),
                   schema_sha256=sha(output / "feature_schema.json"))
    (output / "feature_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report = ["# All-data EEG feature extraction", "",
              f"Completed {len(rows)} trials from {summary['participants']} participants; excluded 0 trials.", "",
              "Each trial has 140 reference, 140 touch, and 140 touch-minus-reference values (14 channels x 5 bands x absolute/relative power). The 140 difference columns are the planned primary predictors; trial IDs and metadata are not predictors.", "",
              "Welch: 128 Hz, 256-sample periodic Hann, 128-sample overlap, nfft 256, constant detrending, one-sided density, mean averaging. Intervals are never concatenated across gaps. PSDs are weighted by their Welch window counts; incomplete trailing windows are not padded or end-aligned.", "",
              "Delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-45 Hz. Trapezoidal integration includes shared boundary points without duplicating area. Relative denominator is integrated 1-45 Hz. Absolute power is microvolts squared; relative power is a fraction. Differences are subtraction, not ratios.", "",
              "All complete confirmed reference/touch intervals are retained. Warning flags do not exclude trials or mask time. Filtering alone does not repair artifacts; these features may contain contamination and are not certified artifact-free.", "",
              "No ratings were joined, no dataset freeze was declared, and no statistical tests or ML models were run. Questionnaire source verification and downstream analysis design remain pending.", "",
              "- [Feature values](features_private.csv)", "- [Separate IDs, quality and provenance metadata](metadata_private.csv)",
              "- [Column schema and settings](feature_schema.json)", "- [Counts and checksums](feature_summary.json)", "",
              "Private research data: keep out of public source control.", ""]
    (output / "FEATURE_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0
