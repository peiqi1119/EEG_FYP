"""Full-dataset provisional filtering and amplitude flags; no final exclusions."""

from collections import Counter
import hashlib
import json
import platform
import shutil

import mne
import numpy as np
import scipy

from tactisense.preprocessing.eeg_artifacts import FS, THRESHOLDS_UV, PADDING_SAMPLES, measure_windows, scenario
from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv
from tactisense.preprocessing.eeg_pilot import PARAMETERS, filter_recording
from tactisense.preprocessing.eeg_quality import load_trial


def trial_id(row):
    return f"{row['participant_id']}_{row['condition']}_T{int(row['trial_position']):02d}_{row['object_code']}"


def validate_plan(timing, matches, headers, expected_count=352):
    if len(timing) != expected_count or len(matches) != expected_count:
        raise ValueError("Unexpected number of timing/matching rows")
    identifiers = [trial_id(row) for row in timing]
    sources = [row["source_file"] for row in timing]
    if len(set(identifiers)) != len(identifiers) or len(set(sources)) != len(sources):
        raise ValueError("Duplicate timing trial/source")
    match_lookup = {trial_id(row): row for row in matches}
    if set(match_lookup) != set(identifiers) or len(match_lookup) != len(matches):
        raise ValueError("Matching and timing trial IDs differ")
    if expected_count == 352:
        groups = Counter(row["participant_id"] for row in timing)
        cells = {(row["participant_id"],row["condition"],row["object_code"]) for row in timing}
        expected_cells = {(participant,condition,f"O{number:02d}") for participant in groups
                          for condition in ("blindfolded","eyes_open") for number in range(1,9)}
        if len(groups) != 22 or set(groups.values()) != {16} or cells != expected_cells:
            raise ValueError("Expected 22 participants with all eight objects in both conditions")
        for participant in groups:
            for condition in ("blindfolded","eyes_open"):
                if {int(r["trial_position"]) for r in timing if r["participant_id"] == participant
                    and r["condition"] == condition} != set(range(1,9)):
                    raise ValueError("Incomplete trial-position coverage")
    for row in timing:
        match = match_lookup[trial_id(row)]
        header = headers.get(row["source_file"])
        if header is None or match["eeg_source_file"] != row["source_file"] or match["eeg_sha256"] != row["sha256"]:
            raise ValueError("Timing/matching source differs")
        if header["sha256"] != row["sha256"]:
            raise ValueError("Timing/header source hash differs")
        if row["timing_status"] not in ("marker_resolved","nominal_fallback_resolved"):
            raise ValueError("Unresolved timing cannot enter provisional batch")
        a,b,c = (int(row[key]) for key in ("reference_start_sample","touch_start_sample","touch_end_sample"))
        total = round(float(header["duration_seconds"])*FS)
        if not 0 <= a < b < c <= total:
            raise ValueError("Invalid sample bounds")


def process_trial(raw_folder, row, header, signals_folder):
    marker = raw_folder / row["marker_file"]
    if not marker.is_file() or hashlib.sha256(marker.read_bytes()).hexdigest() != row["marker_sha256"]:
        raise ValueError("Marker checksum changed")
    total = round(float(header["duration_seconds"])*FS)
    raw,warnings,annotations = load_trial(raw_folder/row["source_file"],row["sha256"],total)
    filtered = filter_recording(raw)
    if filtered.shape != (14,total) or not np.isfinite(filtered).all():
        raise ValueError("Invalid filtered shape or nonfinite samples")
    a,b,c = (int(row[key]) for key in ("reference_start_sample","touch_start_sample","touch_end_sample"))
    periods = dict(reference=(a,b),touch=(b,c))
    measurements = measure_windows(filtered,periods)
    identifier = trial_id(row)
    scenarios = [dict(trial_id=identifier,timing_source=row["timing_source"],
                      **scenario(measurements,periods,limit,padding))
                 for limit in THRESHOLDS_UV for padding in PADDING_SAMPLES]
    target = signals_folder / f"{identifier}.npz"
    if target.exists():
        raise ValueError("Refusing filtered signal overwrite")
    np.savez_compressed(target,filtered_uv=filtered,channel_names=np.array(EEG_CHANNELS),
                        sample_rate_hz=FS,reference_start_sample=a,touch_start_sample=b,touch_end_sample=c,
                        raw_source_sha256=row["sha256"],marker_sha256=row["marker_sha256"],
                        status="provisional_not_artifact_cleaned")
    manifest = dict(trial_id=identifier,participant_id=row["participant_id"],condition=row["condition"],
                    trial_position=row["trial_position"],object_code=row["object_code"],
                    source_file=row["source_file"],source_sha256=row["sha256"],
                    marker_file=row["marker_file"],marker_sha256=row["marker_sha256"],
                    timing_source=row["timing_source"],record_samples=total,
                    reference_start_sample=a,touch_start_sample=b,touch_end_sample=c,
                    filtered_file=f"signals/{identifier}.npz",filtered_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                    import_warnings=" | ".join(warnings),annotation_count=annotations,
                    processing_status="provisional_not_artifact_cleaned",review_status="not_reviewed",
                    automatic_exclusion=False)
    return manifest,[dict(trial_id=identifier,**m) for m in measurements],scenarios


def run(raw_folder,audit_folder,timing_path,output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Batch output is not empty; choose a new --output")
    timing = read_csv(timing_path)
    matches_path = audit_folder/"trial_matches_private.csv"
    headers_path = audit_folder/"recordings_private.csv"
    headers_rows = read_csv(headers_path)
    headers = {r["source_file"]:r for r in headers_rows}
    if len(headers) != len(headers_rows):
        raise ValueError("Duplicate audited headers")
    validate_plan(timing,read_csv(matches_path),headers)
    # Reserve room for uncompressed filtered arrays plus manifests and CSV measurements.
    estimated_bytes = sum(round(float(headers[r["source_file"]]["duration_seconds"])*FS)*14*8 for r in timing)
    if shutil.disk_usage(output.parent).free < estimated_bytes + 100*1024*1024:
        raise ValueError("Insufficient free disk for provisional outputs")
    output.mkdir(parents=True,exist_ok=True)
    (output/"signals").mkdir()
    configuration = dict(status="provisional_not_final_cleaned_dataset",filter=PARAMETERS,
                         screening=dict(window_samples=256,hop_samples=128,thresholds_uv=THRESHOLDS_UV,
                                        padding_samples=PADDING_SAMPLES,threshold_selected=False),
                         artifact_removal=False,automatic_exclusions=0,final_protocol=False,
                         minimum_counted_span_seconds=2,proposed_reference_minimum_seconds=3,
                         proposed_touch_minimum_seconds=6)
    (output/"processing_config.json").write_text(json.dumps(configuration,indent=2)+"\n",encoding="utf-8")
    manifest,metrics,scenarios,errors = [],[],[],[]
    for number,row in enumerate(timing,1):
        try:
            result,measurements,trial_scenarios = process_trial(raw_folder,row,headers[row["source_file"]],output/"signals")
            manifest.append(result); metrics.extend(measurements); scenarios.extend(trial_scenarios)
        except (ValueError,OSError,RuntimeError) as error:
            errors.append(dict(trial_id=trial_id(row),error=str(error)))
        if number % 16 == 0 or number == len(timing):
            print(f"Provisional preparation {number}/{len(timing)}; completed={len(manifest)}, errors={len(errors)}",flush=True)
    fields = ["trial_id","participant_id","condition","trial_position","object_code","source_file","source_sha256",
              "marker_file","marker_sha256","timing_source","record_samples","reference_start_sample","touch_start_sample",
              "touch_end_sample","filtered_file","filtered_sha256","import_warnings","annotation_count","processing_status",
              "review_status","automatic_exclusion"]
    write_csv(output/"processing_manifest_private.csv",manifest,fields)
    write_csv(output/"processing_errors_private.csv",errors,["trial_id","error"])
    write_csv(output/"window_metrics_private.csv",metrics,
              ["trial_id","period","channel","start_sample","stop_sample","peak_to_peak_uv"])
    scenario_fields = ["trial_id","timing_source","threshold_uv","padding_seconds","flagged_channel_windows","review_status",
                       "automatic_exclusion","reference_unflagged_counted_seconds","touch_unflagged_counted_seconds","both_duration_checks_only"]
    write_csv(output/"scenario_durations_private.csv",scenarios,scenario_fields)
    aggregates=[]
    for limit in THRESHOLDS_UV:
        for padding in PADDING_SAMPLES:
            rows=[r for r in scenarios if r["threshold_uv"] == limit and r["padding_seconds"] == padding/FS]
            aggregates.append(dict(threshold_uv=limit,padding_seconds=padding/FS,
                                   trials_with_amplitude_flags=sum(r["flagged_channel_windows"]>0 for r in rows),
                                   duration_checks_met_only=sum(r["both_duration_checks_only"] for r in rows)))
    summary=dict(status="provisional_complete" if not errors else "provisional_incomplete_with_errors",
                 expected_trials=352,completed_trials=len(manifest),errors=len(errors),automatic_exclusions=0,
                 completed_artifact_reviews=0,final_protocol=False,filtering_complete_recording=True,
                 participant_counts=dict(Counter(r["participant_id"] for r in manifest)),
                 timing_source_counts=dict(Counter(r["timing_source"] for r in manifest)),
                 trials_with_import_warnings=sum(bool(r["import_warnings"]) for r in manifest),
                 timing_manifest_sha256=hashlib.sha256(timing_path.read_bytes()).hexdigest(),
                 matching_manifest_sha256=hashlib.sha256(matches_path.read_bytes()).hexdigest(),
                 headers_manifest_sha256=hashlib.sha256(headers_path.read_bytes()).hexdigest(),
                 processing_manifest_sha256=hashlib.sha256((output/"processing_manifest_private.csv").read_bytes()).hexdigest(),
                 processing_config_sha256=hashlib.sha256((output/"processing_config.json").read_bytes()).hexdigest(),
                 software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,mne=mne.__version__),
                 scenarios=aggregates)
    (output/"processing_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    report=["# Full-dataset provisional EEG preparation", "",
            f"Completed {len(manifest)}/352 recordings; processing errors: {len(errors)}. **Not a final cleaned dataset.**", "",
            "The original recordings were not modified or deleted. Full recordings were filtered before segmentation",
            "using the pilot's 128 Hz, 1–45 Hz Butterworth N=4 SOS forward–backward filter with 384-sample odd padding.",
            "Saved NPZ files contain complete filtered signals in microvolts, exact channel order, source/marker hashes",
            "and sample-aligned reference/touch bounds. Long post-stop context is not treated as a trial.", "",
            "Timing: actual touch/stop markers where available; the 16 investigator-confirmed nominal cases remain",
            "labelled separately. Existing pilot files, visual drafts and review statuses remain unchanged.", "",
            "## Exploratory amplitude scenarios", "",
            "No threshold is selected. Windows are 2 s with 1 s hops and a final end-aligned window, measured separately",
            "within reference/touch. Any required-channel excursion above the limit flags the whole window. Padding",
            "can cross the reference/touch boundary. Flagged windows are coarse suspect spans, not exact artifact boundaries.", "",
            "| Limit (µV) | Padding each side (s) | Trials with amplitude flags | Both proposed duration checks met only |",
            "| --- | --- | --- | --- |"]
    report += [f"| {r['threshold_uv']} | {r['padding_seconds']} | {r['trials_with_amplitude_flags']} | {r['duration_checks_met_only']} |" for r in aggregates]
    report += ["", "These are NOT accepted/rejected counts. Unflagged is not clean; amplitude screening misses some",
               "candidate disturbances and does not classify persistent repetitive activity. Filtering does not guarantee",
               "artifact removal. Thresholds and 0/0.5 s padding are unvalidated sensitivity scenarios, not final rules.",
               "Counted time uses provisional ≥2 s continuous spans, ≥3 s reference and ≥6 s touch. Never join across gaps.", "",
               "No final artifact masks, interpolated channels, ICA corrections, cleaned features, statistics or ML results",
               "were produced. All completed records retain not-reviewed/provisional status, regardless of flags.", "",
               "## Outputs", "",
               "- [Processing manifest and output hashes](processing_manifest_private.csv)",
               "- [Processing summary and source/configuration hashes](processing_summary.json)",
               "- [Saved configuration](processing_config.json)",
               "- [Per-channel window ranges](window_metrics_private.csv)",
               "- [Per-trial conditional duration scenarios](scenario_durations_private.csv)",
               "- [Processing errors](processing_errors_private.csv)", "",
               "Signals and manifests are private research data. Keep them in ignored storage, not a public repository.", ""]
    (output/"PREPARATION_REPORT.md").write_text("\n".join(report),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)
    return 1 if errors else 0
