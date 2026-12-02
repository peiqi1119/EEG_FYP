"""Reversible, versioned automated EEG decisions, distinct from human review."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from tactisense.preprocessing.eeg_artifacts import FS, THRESHOLDS_UV, PADDING_SAMPLES, measure_windows, scenario
from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv
from tactisense.preprocessing.eeg_pilot import PARAMETERS
from tactisense.preprocessing.eeg_review import CRITERIA, usable_intervals


POLICY = dict(
    schema_version=1, policy_id="automated_consensus_v1", operational_configuration_frozen=True,
    independently_validated=False, artifact_free_certification=False,
    thresholds_uv=[100,150,200], padding_samples=[0,64], sample_rate_hz=128,
    window_samples=256, hop_samples=128, minimum_span_samples=256,
    minimum_reference_samples=384, minimum_touch_samples=768,
    required_channels=list(EEG_CHANNELS),
    classification="all six pass: meets_automated_rules; all six fail: insufficient_under_automated_rules; mixed: uncertain",
    conservative_intervals="100 microvolt peak-to-peak window limit with 64-sample padding per side",
    override="All open pilot concerns or raw-quality findings remain uncertain, regardless of consensus",
    human_review_status="not_reviewed", source_data_deletion=False,
    method_status="Project-specific operational consensus policy, not a validated artifact classifier",
    policy_development="Specified after exploratory signal-quality inspection; no ratings or ML outcomes used",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify(results, hold_reason=""):
    expected={(limit,padding/FS) for limit in THRESHOLDS_UV for padding in PADDING_SAMPLES}
    keys=[(r["threshold_uv"],r["padding_seconds"]) for r in results]
    if len(keys)!=len(expected) or set(keys)!=expected:
        raise ValueError("Expected one result for each of six scenarios")
    passes=[]
    for row in results:
        a,b=(row[key] for key in ("reference_unflagged_counted_seconds","touch_unflagged_counted_seconds"))
        if not np.isfinite(a) or not np.isfinite(b) or a<0 or b<0:
            raise ValueError("Invalid scenario durations")
        passes.append(a>=3 and b>=6)
    if hold_reason:
        return "uncertain",hold_reason,sum(passes)
    if all(passes):
        return "meets_automated_rules","Duration requirements met under all six specified scenarios; not artifact-free certification",6
    if not any(passes):
        return "insufficient_under_automated_rules","Duration requirements not met under any specified scenario; not a physical artifact diagnosis",0
    return "uncertain","Duration decision depends on amplitude cutoff or padding",sum(passes)


def strict_intervals(measurements,periods):
    flags=[m for m in measurements if m["peak_to_peak_uv"]>100]
    bad=[(m["start_sample"]-64,m["stop_sample"]+64) for m in flags]
    spans={period:usable_intervals(start,stop,bad,minimum_samples=256) for period,(start,stop) in periods.items()}
    return spans,flags


def load_inputs(batch,pilot,quality,expected_trials):
    summary=json.loads((batch/"processing_summary.json").read_text(encoding="utf-8"))
    if summary["status"]!="provisional_complete" or summary["completed_trials"]!=expected_trials or summary["errors"]:
        raise ValueError("Require a complete provisional batch with no errors")
    if sha(batch/"processing_manifest_private.csv")!=summary["processing_manifest_sha256"]:
        raise ValueError("Batch manifest checksum changed")
    if sha(batch/"processing_config.json")!=summary["processing_config_sha256"]:
        raise ValueError("Batch configuration checksum changed")
    configuration=json.loads((batch/"processing_config.json").read_text(encoding="utf-8"))
    if configuration["filter"]!=PARAMETERS:
        raise ValueError("Unexpected upstream filter configuration")
    cases=read_csv(batch/"processing_manifest_private.csv")
    lookup={r["trial_id"]:r for r in cases}
    if len(cases)!=expected_trials or len(lookup)!=len(cases):
        raise ValueError("Duplicate/missing batch trials")
    quality_summary=json.loads((quality/"quality_summary.json").read_text(encoding="utf-8"))
    if quality_summary["timing_manifest_sha256"]!=summary["timing_manifest_sha256"]:
        raise ValueError("Raw quality and batch timing differ")
    raw_rows=read_csv(quality/"trial_quality_private.csv")
    raw_quality={r["trial_id"]:r for r in raw_rows}
    if set(raw_quality)!=set(lookup) or len(raw_quality)!=len(raw_rows):
        raise ValueError("Raw quality IDs differ")
    for identifier,row in lookup.items():
        if raw_quality[identifier]["sha256"]!=row["source_sha256"]:
            raise ValueError("Raw quality source differs from filtered source")
    draft_path=pilot/"PILOT_DRAFT_INTERVALS.json"
    drafts=json.loads(draft_path.read_text(encoding="utf-8"))
    if drafts["review_status"]!="draft_incomplete":
        raise ValueError("Open-concern input status changed; update policy explicitly")
    pilot_rows=read_csv(pilot/"pilot_cases_private.csv")
    pilot_lookup={r["trial_id"]:r for r in pilot_rows}
    held=[r["trial_id"] for r in drafts["trials"]]
    if len(held)!=len(set(held)) or set(held)!=set(pilot_lookup) or not set(held)<=set(lookup):
        raise ValueError("Open pilot concern IDs differ")
    if expected_trials==352 and len(held)!=19:
        raise ValueError("Expected all 19 open pilot concerns; changes require explicit policy revision")
    for identifier in held:
        if pilot_lookup[identifier]["sha256"]!=lookup[identifier]["source_sha256"]:
            raise ValueError("Open pilot concern source differs")
    return cases,raw_quality,set(held)


def run(batch,pilot,quality,output,expected_trials=352):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Automated handling output is not empty; choose a new --output")
    if FS!=128 or list(THRESHOLDS_UV)!=POLICY["thresholds_uv"] or list(PADDING_SAMPLES)!=POLICY["padding_samples"]:
        raise ValueError("Screening constants differ from versioned policy")
    if (CRITERIA["minimum_continuous_seconds"],CRITERIA["minimum_reference_seconds"],CRITERIA["minimum_touch_seconds"])!=(2,3,6):
        raise ValueError("Duration constants differ from versioned policy")
    cases,raw_quality,held=load_inputs(batch,pilot,quality,expected_trials)
    output.mkdir(parents=True,exist_ok=True)
    # Persist the exact operational policy before computing any decision.
    (output/"policy_v1.json").write_text(json.dumps(POLICY,indent=2)+"\n",encoding="utf-8")
    decisions=[]; intervals=[]; all_flags=[]; all_scenarios=[]
    for number,row in enumerate(cases,1):
        identifier=row["trial_id"]
        signal_path=batch/row["filtered_file"]
        if sha(signal_path)!=row["filtered_sha256"]:
            raise ValueError("Filtered signal checksum changed")
        with np.load(signal_path,allow_pickle=False) as data:
            if data["channel_names"].tolist()!=list(EEG_CHANNELS) or float(data["sample_rate_hz"])!=FS:
                raise ValueError("Unexpected channels/rate")
            if str(data["raw_source_sha256"])!=row["source_sha256"] or str(data["marker_sha256"])!=row["marker_sha256"]:
                raise ValueError("Embedded signal source hashes differ")
            values=data["filtered_uv"]
            if values.shape!=(14,int(row["record_samples"])):
                raise ValueError("Filtered signal shape differs")
            bounds={key:int(row[key]) for key in ("reference_start_sample","touch_start_sample","touch_end_sample")}
            if any(int(data[key])!=value for key,value in bounds.items()):
                raise ValueError("Saved signal bounds differ")
            periods=dict(reference=(bounds["reference_start_sample"],bounds["touch_start_sample"]),
                         touch=(bounds["touch_start_sample"],bounds["touch_end_sample"]))
            measurements=measure_windows(values,periods)
        results=[scenario(measurements,periods,limit,padding) for limit in THRESHOLDS_UV for padding in PADDING_SAMPLES]
        all_scenarios.extend(dict(trial_id=identifier,**r) for r in results)
        concerns=[]
        if identifier in held:
            concerns.append("Open AI-assisted pilot concerns; not independently resolved")
        raw=raw_quality[identifier]
        if int(raw["nonfinite_samples"]) or int(raw["constant_run_channel_periods"]) or raw["import_warnings"] or row["import_warnings"]:
            concerns.append("Raw-quality or import finding needs separate handling")
        classification,reason,passing=classify(results,"; ".join(concerns))
        spans,flags=strict_intervals(measurements,periods)
        reference=sum(b-a for a,b in spans["reference"])/FS
        touch=sum(b-a for a,b in spans["touch"])/FS
        selected=classification=="meets_automated_rules"
        if selected and (reference<3 or touch<6):
            raise ValueError("Selected intervals fail strict duration requirement")
        decision=dict(trial_id=identifier,participant_id=row["participant_id"],condition=row["condition"],
                      trial_position=row["trial_position"],object_code=row["object_code"],timing_source=row["timing_source"],
                      classification=classification,reason=reason,passing_scenarios=passing,
                      strict_reference_counted_seconds=reference,strict_touch_counted_seconds=touch,
                      open_pilot_concern=identifier in held,selected_for_automated_v1_analysis=selected,
                      human_review_status="not_reviewed",policy_id=POLICY["policy_id"],
                      filtered_file=os.path.relpath(signal_path,output).replace(os.sep,"/"),
                      filtered_sha256=row["filtered_sha256"],source_sha256=row["source_sha256"])
        decisions.append(decision)
        intervals.append(dict(trial_id=identifier,classification=classification,
                              sample_rate_hz=FS,filtered_file=decision["filtered_file"],filtered_sha256=row["filtered_sha256"],
                              strict_unflagged_intervals_samples=spans,
                              selected_intervals_samples=spans if selected else {},
                              interpretation="Unflagged under operational rules, not certified artifact-free; never concatenate across gaps"))
        all_flags.extend(dict(trial_id=identifier,period=m["period"],channel=m["channel"],
                              window_start_sample=m["start_sample"],window_stop_sample=m["stop_sample"],
                              peak_to_peak_uv=m["peak_to_peak_uv"],
                              padded_start_sample=max(0,m["start_sample"]-64),
                              padded_stop_sample=min(int(row["record_samples"]),m["stop_sample"]+64),
                              reason="Filtered 2 s-window peak-to-peak exceeds 100 microvolts; suspect range, not precise artifact boundary") for m in flags)
        if number%64==0 or number==len(cases):
            print(f"Automated handling {number}/{len(cases)}",flush=True)
    decision_fields=list(decisions[0])
    write_csv(output/"decisions_private.csv",decisions,decision_fields)
    for status,name in [("meets_automated_rules","selected_private.csv"),
                        ("insufficient_under_automated_rules","insufficient_private.csv"),("uncertain","uncertain_private.csv")]:
        write_csv(output/name,[r for r in decisions if r["classification"]==status],decision_fields)
    write_csv(output/"scenario_checks_private.csv",all_scenarios,list(all_scenarios[0]))
    write_csv(output/"flagged_windows_private.csv",all_flags,
              ["trial_id","period","channel","window_start_sample","window_stop_sample","peak_to_peak_uv",
               "padded_start_sample","padded_stop_sample","reason"])
    (output/"intervals_private.json").write_text(json.dumps(intervals,indent=2)+"\n",encoding="utf-8")
    counts=Counter(r["classification"] for r in decisions)
    attrition=[]
    for participant in sorted({r["participant_id"] for r in decisions}):
        rows=[r for r in decisions if r["participant_id"]==participant]
        attrition.append(dict(participant_id=participant,total=len(rows),
                             selected=sum(r["selected_for_automated_v1_analysis"] for r in rows),
                             insufficient=sum(r["classification"]=="insufficient_under_automated_rules" for r in rows),
                             uncertain=sum(r["classification"]=="uncertain" for r in rows)))
    write_csv(output/"participant_attrition_private.csv",attrition,list(attrition[0]))
    summary=dict(status="automated_handling_complete",policy_id=POLICY["policy_id"],
                 independently_validated=False,artifact_free_certification=False,total_trials=len(decisions),
                 classification_counts=dict(counts),open_pilot_concerns_held=len(held),
                 selected_participants=sum(r["selected"]>0 for r in attrition),participants_without_selected_trials=sum(r["selected"]==0 for r in attrition),
                 selected_condition_counts=dict(Counter(r["condition"] for r in decisions if r["selected_for_automated_v1_analysis"])),
                 selected_object_counts=dict(Counter(r["object_code"] for r in decisions if r["selected_for_automated_v1_analysis"])),
                 human_reviews_completed=0,source_files_deleted=0,signals_modified=False,
                 policy_sha256=sha(output/"policy_v1.json"),decisions_sha256=sha(output/"decisions_private.csv"),
                 upstream_summary_sha256=sha(batch/"processing_summary.json"),
                 upstream_manifest_sha256=sha(batch/"processing_manifest_private.csv"),
                 open_concerns_sha256=sha(pilot/"PILOT_DRAFT_INTERVALS.json"),
                 pilot_manifest_sha256=sha(pilot/"pilot_cases_private.csv"),
                 raw_quality_sha256=sha(quality/"trial_quality_private.csv"),
                 implementation_sha256=sha(Path(__file__)),
                 shared_implementation_sha256={name:sha(Path(__file__).parent/name) for name in
                                               ("eeg_artifacts.py","eeg_review.py","eeg_pilot.py")})
    (output/"handling_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    report=["# Automated artifact-handling workflow v1", "", "Date: 2026-11-28.", "",
            "**Operational automated decisions, not independently validated artifact labels or certified-clean EEG.**", "",
            "The user chose automated handling with uncertain cases separate. No original or filtered signal was changed or deleted.",
            "The existing review page remains a human-review tool; its pending statuses were not falsified.", "",
            "## Results", ""]
    report += [f"- {status}: {counts[status]}" for status in ("meets_automated_rules","insufficient_under_automated_rules","uncertain")]
    report += [f"- Participants with at least one selected trial: {summary['selected_participants']} of {len(attrition)}.",
               "", "## Fixed operational policy", "",
               "1. Recompute 2 s / 1 s-hop amplitude windows from all 14 filtered channels, separately in reference and touch.",
               "2. Evaluate all six 100/150/200 µV and 0/0.5 s padding scenarios, with ≥2 s uninterrupted spans and ≥3 s reference/≥6 s touch.",
               "3. All six pass: meets automated rules. All six fail: insufficient under these automated rules. Mixed results: uncertain.",
               "4. Override to uncertain for open pilot concerns (all 19 draft-assessed pilot cases) or raw-quality/import findings.",
               "5. For selected trials only, export the unflagged sample intervals from the conservative 100 µV +0.5 s scenario.",
               "6. Do not concatenate across gaps, interpolate channels, fill missing EEG, or silently switch to touch-only analysis.", "",
               "Settings were recorded before this decision run, but after exploratory inspection of EEG quality. This is not a preregistration.",
               "No questionnaire ratings, demographic outcome differences, statistical significance or ML accuracy were used to choose decisions.",
               "The consensus/holdout design is a project-specific precaution, not an established or validated MNE protocol.", "",
               "## Limits and interpretation", "",
               "Passing every tested scenario is not proof that artifacts are absent. All six share the same amplitude detector and can share its blind spots.",
               "Insufficient means the automated detector/duration combination leaves too little countable time; it does not diagnose physical artifact causes.",
               "Uncertain trials are withheld from this version's selected analysis pool, not judged bad or deleted. Pilot holds are signal-quality-selected, not random.",
               "Selection can bias participant, condition and object coverage. Report attrition before interpreting any downstream analysis; do not present the recruited 22 as the analysed sample automatically.",
               "Questionnaire-only analyses must retain otherwise valid ratings independently of EEG decisions. No features, statistics or ML were run here.",
               "The policy is versioned and reversible: a changed policy must use a fresh output directory and report the changes, not overwrite this run.", "",
               "Method context: [MNE amplitude-rejection guidance](https://mne.tools/stable/auto_tutorials/preprocessing/20_rejecting_bad_data.html)",
               "describes peak-to-peak thresholds and stresses dataset/hardware dependence. It does not validate these numeric limits, duration requirements, consensus or pilot holds.", "",
               "## Outputs", "",
               "- [Versioned policy](policy_v1.json)","- [All decisions and reasons](decisions_private.csv)",
               "- [Selected under automated rules](selected_private.csv)","- [Insufficient under automated rules](insufficient_private.csv)",
               "- [Uncertain cases kept separate](uncertain_private.csv)","- [Selected and diagnostic sample intervals](intervals_private.json)",
               "- [Flagged channel/windows and reasons](flagged_windows_private.csv)","- [Six scenario checks per trial](scenario_checks_private.csv)",
               "- [Participant attrition](participant_attrition_private.csv)","- [Summary and provenance hashes](handling_summary.json)", "",
               "Private participant-coded research data; do not publish these files with source code.", ""]
    (output/"AUTOMATED_HANDLING_REPORT.md").write_text("\n".join(report),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)
    return 0
