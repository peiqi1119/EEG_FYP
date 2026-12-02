"""Initial raw/filtered pilot; not final preprocessing or artifact rejection."""

import hashlib
import json
import math
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import scipy
from scipy import signal

from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv
from tactisense.preprocessing.eeg_quality import load_trial, signal_metrics


FS = 128
PAD_SAMPLES = 384
PARAMETERS = dict(sample_rate_hz=128, cutoff_hz=[1, 45], scipy_design_N=4,
                  representation="SOS", phase="forward-backward", padtype="odd", padlen=384,
                  main_filter_context="complete original recording before segmentation",
                  comparison_context="recording start through stop + 3 seconds, bounded by file end",
                  units="microvolts", artifact_removal=False, final_protocol=False)


def design_filter():
    return signal.butter(4, [1, 45], btype="bandpass", fs=FS, output="sos")


def filter_recording(data):
    if data.ndim != 2 or data.shape[1] <= PAD_SAMPLES or not np.isfinite(data).all():
        raise ValueError("Expected finite channel × time data longer than padding")
    return signal.sosfiltfilt(design_filter(), data, axis=-1, padtype="odd", padlen=PAD_SAMPLES)


def response_plots(output):
    frequencies, response = signal.sosfreqz(design_filter(), worN=8192, fs=FS)
    single = np.abs(response)
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.plot(frequencies, 20 * np.log10(np.maximum(single, 1e-8)), label="Single pass")
    axis.plot(frequencies, 20 * np.log10(np.maximum(single ** 2, 1e-8)), label="Forward–backward")
    for cutoff in (1, 45):
        axis.axvline(cutoff, color="grey", linestyle="--", linewidth=0.8)
    axis.set(xlim=(0, 64), ylim=(-100, 5), xlabel="Frequency (Hz)", ylabel="Amplitude response (dB)",
             title="Initial Butterworth filter: N=4 bandpass, 1–45 Hz, 128 Hz sampling")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "filter_response.png", dpi=130)
    plt.close(figure)

    times = np.arange(20 * FS) / FS
    disturbance = np.zeros((1, len(times)))
    disturbance[0, 8 * FS:9 * FS] = 100
    filtered = filter_recording(disturbance)[0]
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.plot(times, disturbance[0], color="grey", label="Synthetic 100 µV step-like disturbance")
    axis.plot(times, filtered, label="Forward–backward filtered")
    axis.axvline(8, color="darkorange", linestyle="--", label="Disturbance onset")
    axis.set(xlim=(6, 11), xlabel="Time (s)", ylabel="µV", title="Filtering can spread a transient before and after its onset")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "synthetic_transient.png", dpi=130)
    plt.close(figure)


def plot_comparison(raw, filtered, timing, identifier, output):
    start = int(timing["reference_start_sample"])
    stop = int(timing["touch_end_sample"])
    left = max(0, start - FS // 2)
    right = min(raw.shape[1], stop + FS // 2)
    times = np.arange(left, right) / FS
    figure, axes = plt.subplots(14, 2, figsize=(14, 25), sharex=True)
    for index, channel in enumerate(EEG_CHANNELS):
        for column, (data, title, colour) in enumerate(((raw, "raw", "grey"), (filtered, "filtered", "tab:blue"))):
            values = data[index, left:right]
            axis = axes[index, column]
            axis.plot(times, values - np.median(values), color=colour, linewidth=0.6)
            axis.axvspan(float(timing["reference_start_seconds"]), float(timing["touch_start_seconds"]), color="lightgrey", alpha=0.25)
            axis.axvline(float(timing["touch_start_seconds"]), color="darkorange", linestyle="--", linewidth=0.8)
            axis.axvline(float(timing["touch_end_seconds"]), color="darkred", linestyle=":", linewidth=0.8)
            axis.set_title(f"{channel} — {title}; displayed range {np.ptp(values):.1f} µV", fontsize=8)
            axis.set_ylabel("µV (centred)", fontsize=7)
            axis.set_xlim(times[0], times[-1])
            axis.grid(alpha=0.2)
    for axis in axes[-1]:
        axis.set_xlabel("Seconds from recording start")
    figure.suptitle(f"{identifier}\nInitial 1–45 Hz filter, full recording; independent panel y-scales\n"
                   f"{timing['timing_source']} | orange: touch; red: stop; grey shading: reference", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output, dpi=100)
    plt.close(figure)


def run(raw_folder, audit_folder, quality_folder, timing_path, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Pilot output is not empty; choose a new --output")
    timing = read_csv(timing_path)
    quality = read_csv(quality_folder / "trial_quality_private.csv")
    quality_summary = json.loads((quality_folder / "quality_summary.json").read_text(encoding="utf-8"))
    timing_hash = hashlib.sha256(timing_path.read_bytes()).hexdigest()
    if quality_summary["timing_manifest_sha256"] != timing_hash:
        raise ValueError("Quality selection and timing manifest do not match")
    headers = {r["source_file"]: r for r in read_csv(audit_folder / "recordings_private.csv")}
    lookup = {f"{r['participant_id']}_{r['condition']}_T{int(r['trial_position']):02d}_{r['object_code']}": r for r in timing}
    selected = {p.stem for p in (quality_folder / "plots").glob("*.png")}
    if not selected or not selected <= set(lookup):
        raise ValueError("No valid representative quality plots found for pilot selection")
    for condition in ("blindfolded", "eyes_open"):
        fallback = next((key for key, row in lookup.items() if row["condition"] == condition and
                         row["timing_source"] == "investigator_confirmed_nominal_fallback"), None)
        if fallback:
            selected.add(fallback)
    selected.update(key for key, row in lookup.items() if row.get("marker_selection_reason"))
    output.mkdir(parents=True, exist_ok=True)
    (output / "plots").mkdir()
    (output / "signals").mkdir()
    response_plots(output)
    cases, measurements, errors = [], [], []
    for number, identifier in enumerate(sorted(selected), 1):
        row = lookup[identifier]
        try:
            if row["timing_status"] not in ("marker_resolved", "nominal_fallback_resolved"):
                raise ValueError("Pilot trial has unresolved timing")
            marker = raw_folder / row["marker_file"]
            current_marker_hash = hashlib.sha256(marker.read_bytes()).hexdigest() if marker.exists() else ""
            if current_marker_hash != row["marker_sha256"]:
                raise ValueError("Marker source checksum changed")
            total_samples = round(float(headers[row["source_file"]]["duration_seconds"]) * FS)
            raw, import_warnings, _ = load_trial(raw_folder / row["source_file"], row["sha256"], total_samples)
            filtered = filter_recording(raw)
            ref_start, touch_start, stop = (int(row[key]) for key in
                                          ("reference_start_sample", "touch_start_sample", "touch_end_sample"))
            context_end = min(total_samples, math.ceil(float(row["touch_end_seconds"]) * FS) + 3 * FS)
            limited = filter_recording(raw[:, :context_end])
            context_difference = filtered[:, ref_start:stop] - limited[:, ref_start:stop]
            for period, bounds in {"reference": (ref_start, touch_start), "touch": (touch_start, stop)}.items():
                for index, channel in enumerate(EEG_CHANNELS):
                    raw_metrics = signal_metrics(raw[index, bounds[0]:bounds[1]])
                    filtered_metrics = signal_metrics(filtered[index, bounds[0]:bounds[1]])
                    measurements.append(dict(trial_id=identifier, period=period, channel=channel,
                                             raw_range_uv=raw_metrics["peak_to_peak_uv"],
                                             filtered_range_uv=filtered_metrics["peak_to_peak_uv"],
                                             filtered_max_step_uv=filtered_metrics["max_step_uv"],
                                             filtered_nonfinite_samples=filtered_metrics["nonfinite_samples"]))
            np.savez_compressed(output / "signals" / f"{identifier}.npz", raw_uv=raw, filtered_uv=filtered,
                                channel_names=np.array(EEG_CHANNELS), sample_rate_hz=FS,
                                reference_start_sample=ref_start, touch_start_sample=touch_start, touch_end_sample=stop)
            plot_comparison(raw, filtered, row, identifier, output / "plots" / f"{identifier}.png")
            cases.append(dict(trial_id=identifier, timing_source=row["timing_source"], source_file=row["source_file"],
                              sha256=row["sha256"], record_samples=total_samples, comparison_context_samples=context_end,
                              reference_start_sample=ref_start, touch_start_sample=touch_start, touch_end_sample=stop,
                              context_difference_max_uv=float(np.abs(context_difference).max()),
                              context_difference_rms_uv=float(np.sqrt(np.mean(context_difference ** 2))),
                              import_warnings=" | ".join(import_warnings), review_status="pending",
                              automatic_exclusion=False))
        except (ValueError, OSError, RuntimeError) as error:
            errors.append(dict(trial_id=identifier, error=str(error)))
        print(f"Pilot {number}/{len(selected)}", flush=True)
    write_csv(output / "pilot_cases_private.csv", cases,
              ["trial_id", "timing_source", "source_file", "sha256", "record_samples", "comparison_context_samples",
               "reference_start_sample", "touch_start_sample", "touch_end_sample", "context_difference_max_uv",
               "context_difference_rms_uv", "import_warnings", "review_status", "automatic_exclusion"])
    write_csv(output / "channel_comparison_private.csv", measurements,
              ["trial_id", "period", "channel", "raw_range_uv", "filtered_range_uv", "filtered_max_step_uv", "filtered_nonfinite_samples"])
    write_csv(output / "pilot_errors_private.csv", errors, ["trial_id", "error"])
    summary = dict(selected_trials=len(selected), completed_trials=len(cases), errors=len(errors),
                   automatic_exclusions=0, visual_review_complete=False, final_protocol=False,
                   selection="Existing outcome-blind quality plots plus one nominal fallback per condition and confirmed event-selection case",
                   parameters=PARAMETERS, timing_manifest_sha256=timing_hash,
                   quality_summary_sha256=hashlib.sha256((quality_folder / "quality_summary.json").read_bytes()).hexdigest(),
                   max_context_difference_uv=max((r["context_difference_max_uv"] for r in cases), default=None),
                   software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                 mne=mne.__version__, matplotlib=matplotlib.__version__))
    (output / "pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report = ["# Initial preprocessing pilot", "",
              "Pilot only: filtered signals are not accepted/cleaned trials. No artifacts were removed and no trial was automatically excluded.",
              "Filter: Butterworth bandpass 1–45 Hz; SciPy N=4, SOS; forward–backward; 384-sample odd padding at 128 Hz. Complete recordings filtered before slicing.",
              "N=4 produces an eighth-order single-pass bandpass; forward–backward filtering squares its magnitude response. Cutoffs are approximately −6 dB for the combined amplitude response, not −3 dB.",
              "Zero-phase filtering can spread artifacts across touch onset and reference boundaries. Padding does not add observed EEG. Lower raw/filtered ranges are not evidence that artifacts have been removed.",
              "Boundary sensitivity compares full-record filtering against recording-start through stop+3 s (or file end). This is a diagnostic, not an approved alternative. No acceptance threshold or rule was inferred from these differences.",
              "Raw/filtered panels have independent y-scales and are median-centred for display only. NPZ signals retain original microvolt values. Trailing recording context is not an analysis period.",
              "Full visual annotations and the ≥3 s reference / ≥6 s touch usable-interval rules still need review. Do not concatenate over rejected gaps.",
              "", "## Diagnostics", "", "- [Filter response](filter_response.png)",
              "- [Synthetic transient spreading](synthetic_transient.png)", "", "## Trial comparisons", ""]
    report.extend(f"- [{r['trial_id']}](plots/{r['trial_id']}.png)" for r in cases)
    report.extend(["", "## Run summary", "", "```json", json.dumps(summary, indent=2), "```", ""])
    (output / "PILOT_REVIEW.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 1 if errors else 0
