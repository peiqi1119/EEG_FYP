"""Outcome-blind raw-signal screening, not automatic artifact rejection."""

import hashlib
import json
import platform
import warnings
from pathlib import Path

import mne
import numpy as np

from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv


SAMPLE_RATE = 128


def longest_constant_run(values):
    """Number of samples in the longest exactly equal run, including its start."""
    if not len(values):
        return 0
    boundaries = np.r_[0, np.flatnonzero(np.diff(values) != 0) + 1, len(values)]
    return int(np.diff(boundaries).max())


def signal_metrics(values, rate=SAMPLE_RATE):
    finite = np.isfinite(values)
    result = dict(samples=len(values), nonfinite_samples=int((~finite).sum()))
    if not finite.all() or not len(values):
        return dict(result, mean_uv="", std_uv="", peak_to_peak_uv="", max_step_uv="",
                    longest_constant_seconds="", review_constant_run=False)
    constant_seconds = longest_constant_run(values) / rate
    return dict(result, mean_uv=float(np.mean(values)), std_uv=float(np.std(values)),
                peak_to_peak_uv=float(np.ptp(values)),
                max_step_uv=float(np.abs(np.diff(values)).max()) if len(values) > 1 else 0.0,
                longest_constant_seconds=constant_seconds,
                review_constant_run=constant_seconds >= 1.0)


def load_trial(path, expected_hash, stop_sample=1792):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("Source checksum differs from audited manifest")
    with path.open("rb") as handle:
        fixed = handle.read(256)
    if fixed[192:236].startswith(b"EDF+D"):
        raise ValueError("Discontinuous EDF requires explicit gap/timestamp handling")
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        raw = mne.io.read_raw_edf(path, include=list(EEG_CHANNELS), stim_channel=None,
                                  preload=False, verbose="ERROR")
        try:
            if set(raw.ch_names) != set(EEG_CHANNELS) or raw.info["sfreq"] != SAMPLE_RATE:
                raise ValueError("Required EEG channels or sampling rate differs")
            if not isinstance(stop_sample, int) or stop_sample <= 0 or raw.n_times < stop_sample:
                raise ValueError("Requested interval exceeds available samples or has invalid bounds")
            data = raw.get_data(picks=list(EEG_CHANNELS), start=0, stop=stop_sample,
                                units="uV", reject_by_annotation=None, verbose="ERROR")
            annotation_count = len(raw.annotations)
        finally:
            raw.close()
    if data.shape != (14, stop_sample):
        raise ValueError("Unexpected channel/sample shape")
    return data, [str(w.message) for w in captured], annotation_count


def plot_trial(data, row, output, timing):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(7, 2, figsize=(14, 16), sharex=True)
    times = np.arange(data.shape[1]) / SAMPLE_RATE
    for channel, values, axis in zip(EEG_CHANNELS, data, axes.flat):
        axis.plot(times, values - np.median(values), linewidth=0.55)
        axis.axvline(float(timing["touch_start_seconds"]), color="darkorange", linestyle="--", linewidth=1)
        axis.axvspan(float(timing["reference_start_seconds"]), float(timing["touch_start_seconds"]), color="lightgrey", alpha=0.3)
        axis.set_title(f"{channel} | raw peak-to-peak {np.ptp(values):.1f} µV", fontsize=9)
        axis.set_ylabel("µV, median-centred", fontsize=8)
        axis.set_xlim(float(timing["reference_start_seconds"]), float(timing["touch_end_seconds"]))
        axis.grid(alpha=0.2)
    for axis in axes[-1]:
        axis.set_xlabel("Seconds from recording start")
    figure.suptitle(
        f"{row['participant_id']} | {row['condition']} | T{int(row['trial_position']):02d} | {row['object_code']}\n"
        f"Raw EEG | {timing['timing_source']} | touch {float(timing['touch_start_seconds']):.3f}–{float(timing['touch_end_seconds']):.3f} s | independent y-scales", fontsize=10)
    figure.tight_layout(rect=(0, 0, 1, 0.955))
    figure.savefig(output, dpi=110)
    plt.close(figure)


def run(raw_folder, audit_folder, output, timing_path):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Quality output is not empty; choose a new --output")
    matches = read_csv(audit_folder / "trial_matches_private.csv")
    timing_rows = read_csv(timing_path)
    timing_lookup = {r["source_file"]: r for r in timing_rows}
    if len(timing_lookup) != len(timing_rows):
        raise ValueError("Duplicate sources in timing plan")
    headers = {r["source_file"]: r for r in read_csv(audit_folder / "recordings_private.csv")}
    sources = [r["eeg_source_file"] for r in matches]
    if len(matches) != 352 or "" in sources or len(set(sources)) != len(sources):
        raise ValueError("Expected 352 unique matched EEG sources before quality screening")
    output.mkdir(parents=True, exist_ok=True)
    channel_rows, trial_rows, review_rows, error_rows, unresolved_rows = [], [], [], [], []
    for number, row in enumerate(matches, 1):
        identifier = f"{row['participant_id']}_{row['condition']}_T{int(row['trial_position']):02d}_{row['object_code']}"
        context = dict(trial_id=identifier, participant_id=row["participant_id"], condition=row["condition"],
                       trial_position=row["trial_position"], object_code=row["object_code"])
        timing = timing_lookup.get(row["eeg_source_file"])
        if timing is None or timing["timing_status"] not in ("marker_resolved", "nominal_fallback_resolved"):
            unresolved_rows.append(dict(context, reason=timing["timing_reason"] if timing else "Absent from timing plan"))
            continue
        try:
            marker_path = raw_folder / timing["marker_file"]
            current_marker_hash = hashlib.sha256(marker_path.read_bytes()).hexdigest() if marker_path.is_file() else ""
            if timing["sha256"] != row["eeg_sha256"] or current_marker_hash != timing["marker_sha256"]:
                raise ValueError("Timing plan source/marker checksum differs")
            ref_start, touch_start, touch_end = (int(timing[k]) for k in
                                                ("reference_start_sample", "touch_start_sample", "touch_end_sample"))
            if not 0 <= ref_start < touch_start < touch_end:
                raise ValueError("Invalid timing plan sample bounds")
            data, import_warnings, annotation_count = load_trial(raw_folder / row["eeg_source_file"], row["eeg_sha256"], touch_end)
            measurements = []
            for period, (start, stop) in {"reference": (ref_start, touch_start), "touch": (touch_start, touch_end)}.items():
                for channel, values in zip(EEG_CHANNELS, data[:, start:stop]):
                    metric = signal_metrics(values)
                    channel_rows.append(dict(context, period=period, channel=channel, **metric))
                    measurements.append(metric)
            header = headers[row["eeg_source_file"]]
            summary = dict(context, nonfinite_samples=sum(m["nonfinite_samples"] for m in measurements),
                           constant_run_channel_periods=sum(m["review_constant_run"] for m in measurements),
                           max_peak_to_peak_uv=max((m["peak_to_peak_uv"] for m in measurements if m["peak_to_peak_uv"] != ""), default=0),
                           max_step_uv=max((m["max_step_uv"] for m in measurements if m["max_step_uv"] != ""), default=0),
                           recording_duration_seconds=header["duration_seconds"],
                           filename_variant=header["filename_variant"],
                           import_warnings=" | ".join(import_warnings), annotation_count=annotation_count,
                           quality_status="pending_visual_review", automatic_exclusion=False,
                           timing_source=timing["timing_source"],
                           reference_start_seconds=timing["reference_start_seconds"],
                           touch_start_seconds=timing["touch_start_seconds"], touch_end_seconds=timing["touch_end_seconds"],
                           reference_duration_seconds=timing["reference_duration_seconds"], touch_duration_seconds=timing["touch_duration_seconds"],
                           source_file=row["eeg_source_file"], sha256=row["eeg_sha256"])
            trial_rows.append(summary)
            review_rows.append(dict(context, review_status="pending", reviewer="", affected_channels="",
                                    artifact_onset_seconds="", artifact_end_seconds="", reason="",
                                    decision="", reviewed_at=""))
        except (OSError, ValueError, RuntimeError) as error:
            error_rows.append(dict(context, error=str(error)))
        if number % 64 == 0 or number == len(matches):
            print(f"Screened {number}/{len(matches)} recordings", flush=True)

    # Representative cases, known inventory exceptions and high raw amplitudes.
    # Ranking does not choose analysis thresholds or reject observations.
    selected = set()
    for participant in ("P001", "P012"):
        for condition in ("blindfolded", "eyes_open"):
            first = next((r for r in trial_rows if r["participant_id"] == participant and r["condition"] == condition), None)
            if first:
                selected.add(first["trial_id"])
    for row in trial_rows:
        if float(row["recording_duration_seconds"]) > 25 or row["filename_variant"] == "True":
            selected.add(row["trial_id"])
    for row in sorted(trial_rows, key=lambda r: r["max_peak_to_peak_uv"], reverse=True)[:5]:
        selected.add(row["trial_id"])
    plots = output / "plots"
    plots.mkdir()
    report = ["# Raw EEG signal-quality screening", "",
              "This is an outcome-blind preliminary screen, not artifact rejection or a completed visual review.",
              "Complete pairs: reference is up to the last 4 s before touch; touch runs from touch to stop marker. Extra recording time is not an analysis period.",
              "Incomplete pairs: investigator confirms reference [0,4) s and touch [4,14) s. These trials are explicitly labelled nominal fallback, not actual-marker timed. No automatic exclusions.",
              "Malformed complete or duplicate markers remain unresolved rather than silently falling back. Earlier screening outputs are historical; use this report's timing sources and manifest.",
              "All signals are raw and unfiltered; DC offsets and drift affect raw amplitude measurements.",
              "An exactly repeated-value run of at least 1 s is flagged for inspection only; it is not a final retention rule.",
              "Amplitude ranking selects review plots, not exclusions. No ratings were used to select cases.",
              "The review template is blank/pending. Enter actual artifacts and decisions after inspecting traces; do not treat all trials as accepted.",
              "MNE annotations are counted but not automatically omitted; EDF+D files require separate gap handling.",
              "", "## Initial review plots", "",
              "Plots use participant codes but remain private research data. Panels have independent y-scales.", ""]
    for row in matches:
        identifier = f"{row['participant_id']}_{row['condition']}_T{int(row['trial_position']):02d}_{row['object_code']}"
        if identifier in selected:
            timing = timing_lookup[row["eeg_source_file"]]
            data, _, _ = load_trial(raw_folder / row["eeg_source_file"], row["eeg_sha256"], int(timing["touch_end_sample"]))
            if np.isfinite(data).all():
                plot_trial(data, row, plots / f"{identifier}.png", timing)
                report.append(f"- [{identifier}](plots/{identifier}.png)")
    write_csv(output / "channel_metrics_private.csv", channel_rows,
              ["trial_id", "participant_id", "condition", "trial_position", "object_code", "period", "channel",
               "samples", "nonfinite_samples", "mean_uv", "std_uv", "peak_to_peak_uv", "max_step_uv",
               "longest_constant_seconds", "review_constant_run"])
    write_csv(output / "trial_quality_private.csv", trial_rows,
              ["trial_id", "participant_id", "condition", "trial_position", "object_code", "nonfinite_samples",
               "constant_run_channel_periods", "max_peak_to_peak_uv", "max_step_uv", "recording_duration_seconds",
               "filename_variant", "import_warnings", "annotation_count", "quality_status", "automatic_exclusion", "timing_source",
               "reference_start_seconds", "touch_start_seconds", "touch_end_seconds", "reference_duration_seconds",
               "touch_duration_seconds", "source_file", "sha256"])
    write_csv(output / "visual_review_template_private.csv", review_rows,
              ["trial_id", "participant_id", "condition", "trial_position", "object_code", "review_status", "reviewer",
               "affected_channels", "artifact_onset_seconds", "artifact_end_seconds", "reason", "decision", "reviewed_at"])
    write_csv(output / "import_errors_private.csv", error_rows,
              ["trial_id", "participant_id", "condition", "trial_position", "object_code", "error"])
    write_csv(output / "unresolved_timing_private.csv", unresolved_rows,
              ["trial_id", "participant_id", "condition", "trial_position", "object_code", "reason"])
    import matplotlib
    summary = dict(recordings_attempted=len(matches), recordings_screened=len(trial_rows), import_errors=len(error_rows),
                   unresolved_timing=len(unresolved_rows),
                   actual_marker_trials=sum(r["timing_source"] == "actual_markers" for r in trial_rows),
                   nominal_fallback_trials=sum(r["timing_source"] == "investigator_confirmed_nominal_fallback" for r in trial_rows),
                   nominal_fallback_applied=any(r["timing_source"] == "investigator_confirmed_nominal_fallback" for r in trial_rows),
                   channel_period_measurements=len(channel_rows), trials_with_nonfinite_samples=sum(r["nonfinite_samples"] > 0 for r in trial_rows),
                   trials_with_constant_run_flags=sum(r["constant_run_channel_periods"] > 0 for r in trial_rows),
                   trials_with_import_warnings=sum(bool(r["import_warnings"]) for r in trial_rows),
                   plots_generated=len(list(plots.glob("*.png"))), automatically_excluded_trials=0,
                   visual_review_complete=False, filtering_performed=False,
                   timing_rule="Complete pairs: actual touch/stop markers and up to 4 s pre-touch reference. Incomplete pairs: investigator-confirmed reference 0–4 s, touch 4–14 s; separate timing-source labels",
                   timing_manifest_sha256=hashlib.sha256(timing_path.read_bytes()).hexdigest(),
                   flat_run_screen_seconds=1.0, sample_rate_hz=128,
                   software=dict(python=platform.python_version(), mne=mne.__version__, numpy=np.__version__, matplotlib=matplotlib.__version__),
                   input_manifest_sha256=hashlib.sha256((audit_folder / "trial_matches_private.csv").read_bytes()).hexdigest())
    (output / "quality_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report.extend(["", "## Aggregate summary", "", "```json", json.dumps(summary, indent=2), "```", ""])
    (output / "QUALITY_REVIEW.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 1 if error_rows else 0
