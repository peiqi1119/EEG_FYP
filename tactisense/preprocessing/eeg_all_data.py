"""All-collected-trials analysis manifest; quality flags never gate inclusion."""

from collections import Counter, defaultdict
import hashlib
import json
import os

import numpy as np

from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def all_periods(row):
    a,b,c=(int(row[key]) for key in ("reference_start_sample","touch_start_sample","touch_end_sample"))
    if not 0<=a<b<c<=int(row["record_samples"]):
        raise ValueError("Invalid analysis bounds; do not silently drop a trial")
    return dict(reference=[[a,b]],touch=[[b,c]])


def run(prepared,prior,output,expected_trials=352):
    if output.exists() and any(output.iterdir()):
        raise ValueError("All-data output is not empty; choose a new --output")
    upstream=json.loads((prepared/"processing_summary.json").read_text(encoding="utf-8"))
    if upstream["status"]!="provisional_complete" or upstream["completed_trials"]!=expected_trials or upstream["errors"]:
        raise ValueError("Expected a complete provisional input batch")
    if sha(prepared/"processing_manifest_private.csv")!=upstream["processing_manifest_sha256"]:
        raise ValueError("Processing manifest changed")
    cases=read_csv(prepared/"processing_manifest_private.csv")
    if len(cases)!=expected_trials or len({r["trial_id"] for r in cases})!=len(cases):
        raise ValueError("Missing/duplicate trials")
    if expected_trials==352:
        cells={(r["participant_id"],r["condition"],r["object_code"]) for r in cases}
        participants={r["participant_id"] for r in cases}
        if len(participants)!=22 or cells!={(p,c,f"O{n:02d}") for p in participants
                                           for c in ("blindfolded","eyes_open") for n in range(1,9)}:
            raise ValueError("Full participant/object/condition coverage differs")
    prior_summary=json.loads((prior/"handling_summary.json").read_text(encoding="utf-8"))
    if prior_summary["upstream_manifest_sha256"]!=upstream["processing_manifest_sha256"] or prior_summary["decisions_sha256"]!=sha(prior/"decisions_private.csv"):
        raise ValueError("Historical diagnostic provenance differs")
    old_rows=read_csv(prior/"decisions_private.csv")
    old={r["trial_id"]:r for r in old_rows}
    if set(old)!={r["trial_id"] for r in cases} or len(old_rows)!=len(old):
        raise ValueError("Historical diagnostic IDs differ")
    scenarios=read_csv(prepared/"scenario_durations_private.csv")
    flags=defaultdict(list)
    for result in scenarios:
        if result["trial_id"] not in old:
            raise ValueError("Unexpected screening trial")
        flags[result["trial_id"]].append(result)
    expected_scenarios={(str(limit),str(padding)) for limit in (100,150,200) for padding in (0.0,0.5)}
    decisions=[]; intervals=[]
    for row in cases:
        identifier=row["trial_id"]
        if len(flags[identifier])!=6 or {(r["threshold_uv"],r["padding_seconds"]) for r in flags[identifier]}!=expected_scenarios:
            raise ValueError("Missing/duplicate quality scenarios")
        signal=prepared/row["filtered_file"]
        if sha(signal)!=row["filtered_sha256"] or old[identifier]["source_sha256"]!=row["source_sha256"]:
            raise ValueError("Filtered source or historical source changed")
        spans=all_periods(row)
        with np.load(signal,allow_pickle=False) as data:
            if data["filtered_uv"].shape!=(14,int(row["record_samples"])) or not np.isfinite(data["filtered_uv"]).all():
                raise ValueError("Invalid filtered data; no silent trial exclusion or imputation")
            if data["channel_names"].tolist()!=list(EEG_CHANNELS) or float(data["sample_rate_hz"])!=128:
                raise ValueError("Unexpected channels or sample rate")
            for key in ("reference_start_sample","touch_start_sample","touch_end_sample"):
                if int(data[key])!=int(row[key]):
                    raise ValueError("Saved timing bounds differ")
        decision=dict(trial_id=identifier,participant_id=row["participant_id"],condition=row["condition"],
                      trial_position=row["trial_position"],object_code=row["object_code"],timing_source=row["timing_source"],
                      included_for_all_data_analysis=True,selection_reason="User requested all collected trials; quality flags do not exclude",
                      quality_status="not_certified_artifact_free",human_review_status="not_reviewed",
                      amplitude_flag_in_any_scenario=any(int(r["flagged_channel_windows"])>0 for r in flags[identifier]),
                      prior_automated_classification=old[identifier]["classification"],
                      filtered_file=os.path.relpath(signal,output).replace(os.sep,"/"),
                      filtered_sha256=row["filtered_sha256"],source_sha256=row["source_sha256"],
                      reference_start_sample=row["reference_start_sample"],touch_start_sample=row["touch_start_sample"],
                      touch_end_sample=row["touch_end_sample"])
        decisions.append(decision)
        intervals.append(dict(trial_id=identifier,sample_rate_hz=128,selected_intervals_samples=spans,
                              filtered_file=decision["filtered_file"],filtered_sha256=row["filtered_sha256"],
                              artifact_mask_applied=False,quality_status="not_certified_artifact_free"))
    output.mkdir(parents=True,exist_ok=True)
    policy=dict(policy_id="all_collected_trials_v1",user_requested_all_data=True,automatic_trial_exclusion=False,
                automatic_time_masking=False,channel_interpolation=False,artifact_correction_applied=False,
                filter_only_preprocessing=True,quality_flags_are_warnings_only=True,
                use_confirmed_marker_or_nominal_bounds=True,include_post_stop_context=False,
                prior_automated_subset_role="Historical diagnostic only, not the default analysis set",
                artifact_free_certification=False,
                limitation="Retaining all trials preserves collected coverage but may retain contamination that biases EEG features and inference")
    (output/"analysis_policy.json").write_text(json.dumps(policy,indent=2)+"\n",encoding="utf-8")
    write_csv(output/"all_trials_private.csv",decisions,list(decisions[0]))
    (output/"intervals_private.json").write_text(json.dumps(intervals,indent=2)+"\n",encoding="utf-8")
    write_csv(output/"quality_scenarios_private.csv",scenarios,list(scenarios[0]))
    summary=dict(policy_id=policy["policy_id"],included_trials=len(decisions),excluded_trials=0,
                 participants=len({r["participant_id"] for r in decisions}),
                 condition_counts=dict(Counter(r["condition"] for r in decisions)),
                 object_counts=dict(Counter(r["object_code"] for r in decisions)),
                 timing_source_counts=dict(Counter(r["timing_source"] for r in decisions)),
                 participants_with_all_16_trials=sum(n==16 for n in Counter(r["participant_id"] for r in decisions).values()),
                 trials_with_amplitude_warning=sum(r["amplitude_flag_in_any_scenario"] for r in decisions),
                 artifact_free_certification=False,prior_automated_subset_is_default=False,
                 upstream_manifest_sha256=sha(prepared/"processing_manifest_private.csv"),
                 prior_decisions_sha256=sha(prior/"decisions_private.csv"),
                 analysis_policy_sha256=sha(output/"analysis_policy.json"),
                 all_trials_sha256=sha(output/"all_trials_private.csv"),
                 intervals_sha256=sha(output/"intervals_private.json"))
    (output/"all_data_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    report=["# All-collected-data analysis manifest", "", "Date: 2026-11-28.", "",
            "The user explicitly requested retaining all collected trials. This policy supersedes the 66-trial automated subset as the default analysis population.", "",
            f"Included: {len(decisions)} trials from {summary['participants']} participants. Excluded: 0.",
            f"Conditions: {summary['condition_counts']}. Every participant retains the full collected object/condition coverage.", "",
            "## What is included", "",
            "Existing full-record 1–45 Hz filtered signals are reused without modification. Each trial uses its complete confirmed reference and touch periods.",
            "336 trials use actual markers; 16 use the investigator-confirmed nominal reference 0–4 s and touch 4–14 s.",
            "Long post-stop recording context, duplicate exports and non-EEG channels do not become extra trials. This means all formal trials, not all exported copies or every recorded second.",
            "No amplitude/duration/pilot-hold rule removes trials or time spans in this version. No channel interpolation, replacement values, ICA correction or artifact repair is applied.", "",
            "## Quality limitations are retained", "",
            f"{summary['trials_with_amplitude_warning']} trials have an amplitude warning in at least one exploratory scenario; they remain included.",
            "Flags and previous operational classifications remain visible as diagnostics only. Previous uncertain cases are included by user policy, not relabelled clean.",
            "Filtering alone does not establish artifact-free EEG. Including contamination may distort band power, correlations, condition/gender differences and ML prediction.",
            "Complete counts do not guarantee unbiased or scientifically reliable results. Report filter-only preprocessing, unresolved quality concerns and sensitivity to preprocessing.",
            "Do not claim that contaminated data were repaired, human reviewed, or accepted by a validated artifact classifier. Do not treat quality flags as physiological/affective labels.", "",
            "## Outputs", "",
            "- [All 352 included trial records with warning fields](all_trials_private.csv)",
            "- [Complete reference/touch sample intervals, without artifact masking](intervals_private.json)",
            "- [Warning-only amplitude scenarios](quality_scenarios_private.csv)",
            "- [Explicit all-data policy](analysis_policy.json)",
            "- [Counts and provenance hashes](all_data_summary.json)", "",
            "Original/filtered signals, previous diagnostic outputs and questionnaires remain unchanged. No EEG features, statistical tests or ML models were produced by this command.",
            "Private research material; keep out of public source control.", ""]
    (output/"ALL_DATA_REPORT.md").write_text("\n".join(report),encoding="utf-8")
    print(json.dumps(summary,indent=2))
    return 0
