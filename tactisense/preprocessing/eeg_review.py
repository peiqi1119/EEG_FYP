"""Prepare a local pilot review and assess recorded, explicit artifact decisions."""

import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path

from tactisense.ingestion.eeg_audit import EEG_CHANNELS, read_csv, write_csv
from tactisense.paths import ROOT


REVIEW_TEMPLATE = ROOT / "prototype" / "review_page.html"


CRITERIA = dict(sample_rate_hz=128, minimum_continuous_seconds=2,
                minimum_reference_seconds=3, minimum_touch_seconds=6,
                common_channels=list(EEG_CHANNELS), final_protocol=False)


def usable_intervals(start, end, artifacts, minimum_samples=256):
    """Subtract the union of artifact intervals; never concatenate over gaps."""
    clipped = sorted((max(start, a), min(end, b)) for a, b in artifacts if a < end and b > start)
    merged = []
    for a, b in clipped:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    good, cursor = [], start
    for a, b in merged:
        if a - cursor >= minimum_samples:
            good.append((cursor, a))
        cursor = b
    if end - cursor >= minimum_samples:
        good.append((cursor, end))
    return good


def assess_trial(trial, review):
    status = review.get("review_status", "pending")
    if status == "pending":
        return dict(status="pending_review", reference_usable_seconds=None, touch_usable_seconds=None,
                    reference_intervals=[], touch_intervals=[], reason="Not explicitly reviewed")
    if status not in ("reviewed_no_artifacts", "reviewed_with_artifacts"):
        raise ValueError("Unknown review status")
    if not str(review.get("reviewer", "")).strip() or not review.get("reviewed_at"):
        raise ValueError("Completed review requires reviewer and timestamp")
    reviewed_at = datetime.fromisoformat(review["reviewed_at"].replace("Z", "+00:00"))
    if reviewed_at.tzinfo is None:
        raise ValueError("Review timestamp must include timezone")
    artifacts = review.get("artifacts", [])
    if not isinstance(artifacts, list):
        raise ValueError("Artifacts must be a list")
    if (status == "reviewed_with_artifacts") != bool(artifacts):
        raise ValueError("Review status disagrees with artifact list")
    bounds = []
    for artifact in artifacts:
        onset, end = float(artifact["onset_seconds"]), float(artifact["end_seconds"])
        channels = artifact["channels"]
        if not isinstance(channels, list) or not channels or not set(channels) <= set(EEG_CHANNELS):
            raise ValueError("Artifact channels must be non-empty exact EEG labels")
        if not math.isfinite(onset) or not math.isfinite(end) or not 0 <= onset < end <= trial["record_samples"] / 128:
            raise ValueError("Artifact interval is non-finite, reversed or outside recording")
        if not str(artifact.get("reason", "")).strip():
            raise ValueError("Artifact interval needs a reason")
        # Any affected required channel makes this time unusable for the common-channel analysis.
        bounds.append((math.ceil(onset * 128), math.ceil(end * 128)))
    ref = usable_intervals(trial["reference_start_sample"], trial["touch_start_sample"], bounds)
    touch = usable_intervals(trial["touch_start_sample"], trial["touch_end_sample"], bounds)
    ref_seconds = sum(b - a for a, b in ref) / 128
    touch_seconds = sum(b - a for a, b in touch) / 128
    eligible = ref_seconds >= 3 and touch_seconds >= 6
    return dict(status="eligible_under_initial_rules" if eligible else "fails_initial_duration_rules",
                reference_usable_seconds=ref_seconds, touch_usable_seconds=touch_seconds,
                reference_intervals=ref, touch_intervals=touch,
                reason="Initial duration criteria only; not final protocol approval")


def prepare(pilot, timing_path, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Review output is not empty; choose a new --output")
    cases = read_csv(pilot / "pilot_cases_private.csv")
    summary = json.loads((pilot / "pilot_summary.json").read_text(encoding="utf-8"))
    if summary["timing_manifest_sha256"] != hashlib.sha256(timing_path.read_bytes()).hexdigest():
        raise ValueError("Pilot and current timing manifest differ")
    trials = []
    for row in cases:
        image = pilot / "plots" / f"{row['trial_id']}.png"
        if not image.is_file():
            raise ValueError("Missing pilot comparison plot")
        trials.append(dict(trial_id=row["trial_id"], source_sha256=row["sha256"],
                           timing_source=row["timing_source"], record_samples=int(row["record_samples"]),
                           reference_start_sample=int(row["reference_start_sample"]),
                           touch_start_sample=int(row["touch_start_sample"]), touch_end_sample=int(row["touch_end_sample"]),
                           plot=os.path.relpath(image, output).replace(os.sep, "/"),
                           plot_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                           review_status="pending", reviewer="", reviewed_at="", artifacts=[]))
    document = dict(schema_version=1, pilot_manifest_sha256=hashlib.sha256((pilot / "pilot_cases_private.csv").read_bytes()).hexdigest(),
                    timing_manifest_sha256=summary["timing_manifest_sha256"], criteria=CRITERIA, trials=trials)
    output.mkdir(parents=True, exist_ok=True)
    (output / "annotations_template.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    template = REVIEW_TEMPLATE.read_text(encoding="utf-8")
    payload = json.dumps(document).replace("</", "<\\/")
    (output / "REVIEW.html").write_text(template.replace("__REVIEW_DATA__", payload), encoding="utf-8")
    print(json.dumps(dict(pilot_trials=len(trials), pending=len(trials), page=str(output / "REVIEW.html")), indent=2))
    return 0


def assess(pilot, timing_path, annotations_path, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Retention output is not empty; choose a new --output")
    document = json.loads(annotations_path.read_text(encoding="utf-8"))
    expected_pilot_hash = hashlib.sha256((pilot / "pilot_cases_private.csv").read_bytes()).hexdigest()
    if document.get("schema_version") != 1 or document.get("pilot_manifest_sha256") != expected_pilot_hash:
        raise ValueError("Annotation schema/pilot manifest differs")
    if document.get("timing_manifest_sha256") != hashlib.sha256(timing_path.read_bytes()).hexdigest():
        raise ValueError("Annotations refer to different timing")
    if document.get("criteria") != CRITERIA:
        raise ValueError("Annotation criteria differ from initial documented rules")
    cases = read_csv(pilot / "pilot_cases_private.csv")
    reviews = {r["trial_id"]: r for r in document["trials"]}
    if len(reviews) != len(document["trials"]) or set(reviews) != {c["trial_id"] for c in cases}:
        raise ValueError("Duplicate/missing/unrecognised annotation trial IDs")
    results = []
    for case in cases:
        trial = {k: int(case[k]) for k in ("record_samples", "reference_start_sample", "touch_start_sample", "touch_end_sample")}
        review = reviews[case["trial_id"]]
        try:
            if review["source_sha256"] != case["sha256"] or any(review.get(k) != v for k, v in trial.items()):
                raise ValueError("Annotation source or sample bounds differ from pilot")
            result = assess_trial(trial, review)
        except (ValueError, KeyError, TypeError) as error:
            result = dict(status="invalid_review", reference_usable_seconds=None, touch_usable_seconds=None,
                          reference_intervals=[], touch_intervals=[], reason=str(error))
        results.append(dict(trial_id=case["trial_id"], timing_source=case["timing_source"], **result))
    output.mkdir(parents=True, exist_ok=True)
    (output / "retention_intervals_private.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "retention_summary_private.csv", [
        {k: r[k] for k in ("trial_id", "timing_source", "status", "reference_usable_seconds", "touch_usable_seconds", "reason")} for r in results
    ], ["trial_id", "timing_source", "status", "reference_usable_seconds", "touch_usable_seconds", "reason"])
    summary = dict(pilot_trials=len(results), pending=sum(r["status"] == "pending_review" for r in results),
                   eligible=sum(r["status"] == "eligible_under_initial_rules" for r in results),
                   fails_initial_rules=sum(r["status"] == "fails_initial_duration_rules" for r in results),
                   invalid=sum(r["status"] == "invalid_review" for r in results), final_protocol=False,
                   automatic_source_deletions=0, criteria=CRITERIA,
                   annotations_sha256=hashlib.sha256(annotations_path.read_bytes()).hexdigest())
    (output / "retention_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if summary["pending"] or summary["invalid"] else 0
