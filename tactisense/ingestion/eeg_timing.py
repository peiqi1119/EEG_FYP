"""Marker intervals with investigator-confirmed nominal fallback for missing events."""

import hashlib
import json
import math

from tactisense.ingestion.eeg_audit import read_csv, write_csv


def marker_intervals(events, duration_seconds, rate=128):
    touches = [r for r in events if r.get("type", "").strip().casefold() == "touch"]
    stops = [r for r in events if r.get("type", "").strip().casefold() == "stop"]
    if len(touches) != 1 or len(stops) != 1:
        raise ValueError(f"Requires one touch and one stop marker; found {len(touches)}/{len(stops)}")
    touch, stop = float(touches[0]["latency"]), float(stops[0]["latency"])
    if not all(math.isfinite(t) for t in (touch, stop, duration_seconds)):
        raise ValueError("Non-finite marker/duration")
    if not 0 < touch < stop <= duration_seconds:
        raise ValueError("Marker order/range is invalid")
    reference_start = max(0.0, touch - 4.0)
    # Include sample timestamps >= interval start and < interval end.
    ref_start, touch_start, touch_end = (math.ceil(t * rate) for t in (reference_start, touch, stop))
    if (touch_start - ref_start) / rate < 3 or (touch_end - touch_start) / rate < 6:
        raise ValueError("Insufficient nominal reference/touch duration for initial retention plan")
    return dict(reference_start_seconds=reference_start, touch_start_seconds=touch, touch_end_seconds=stop,
                reference_start_sample=ref_start, touch_start_sample=touch_start, touch_end_sample=touch_end,
                reference_samples=touch_start - ref_start, touch_samples=touch_end - touch_start,
                reference_duration_seconds=(touch_start - ref_start) / rate,
                touch_duration_seconds=(touch_end - touch_start) / rate)


def resolve_intervals(events, duration_seconds, rate=128):
    touches = [r for r in events if r.get("type", "").strip().casefold() == "touch"]
    stops = [r for r in events if r.get("type", "").strip().casefold() == "stop"]
    if len(touches) == 1 and len(stops) == 1:
        return dict(marker_intervals(events, duration_seconds, rate), timing_status="marker_resolved",
                    timing_source="actual_markers",
                    timing_reason="Investigator confirms actual contact/removal markers; manual timing precision")
    if len(touches) > 1 or len(stops) > 1:
        raise ValueError("Ambiguous duplicate events require review, not nominal fallback")
    nominal = [dict(type="touch", latency="4"), dict(type="stop", latency="14")]
    return dict(marker_intervals(nominal, duration_seconds, rate), timing_status="nominal_fallback_resolved",
                timing_source="investigator_confirmed_nominal_fallback",
                timing_reason=f"Investigator confirms 4–14 s for incomplete-marker recordings; observed touch/stop counts {len(touches)}/{len(stops)}; original marker file preserved")


def select_confirmed_events(events, marker_file, marker_hash, selections):
    matches = [s for s in selections if s["marker_file"] == marker_file]
    if not matches:
        return events, ""
    if len(matches) != 1 or matches[0]["marker_sha256"] != marker_hash:
        raise ValueError("Marker selection is ambiguous or source checksum changed")
    selection = matches[0]
    touch_index = selection["touch_event_number"] - 1
    stop_index = selection["stop_event_number"] - 1
    if not 0 <= touch_index < stop_index < len(events):
        raise ValueError("Confirmed marker row numbers are invalid")
    chosen = [events[touch_index], events[stop_index]]
    if [e.get("type", "").strip().casefold() for e in chosen] != ["touch", "stop"]:
        raise ValueError("Confirmed rows no longer contain touch then stop")
    return chosen, selection["reason"]


def run(raw, audit, output, corrections_path=None):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Timing output is not empty; choose a new --output")
    matches = read_csv(audit / "trial_matches_private.csv")
    corrections = json.loads(corrections_path.read_text(encoding="utf-8")) if corrections_path else {}
    headers = {r["source_file"]: r for r in read_csv(audit / "recordings_private.csv")}
    if len(matches) != 352 or len({r["eeg_source_file"] for r in matches}) != 352:
        raise ValueError("Expected 352 distinct matched EEG sources")
    rows = []
    for match in matches:
        name = match["eeg_source_file"]
        marker_name = name[:-4] + "_intervalMarker.csv"
        marker_path = raw / marker_name
        row = {key: match[key] for key in ("participant_id", "condition", "trial_position", "object_code")}
        row.update(source_file=name, sha256=match["eeg_sha256"], marker_file=marker_name,
                   marker_sha256=hashlib.sha256(marker_path.read_bytes()).hexdigest() if marker_path.is_file() else "",
                   timing_status="unresolved", timing_source="unresolved", timing_reason="", marker_selection_reason="",
                   ignored_marker_events=0, reference_start_seconds="",
                   touch_start_seconds="", touch_end_seconds="", reference_start_sample="", touch_start_sample="",
                   touch_end_sample="", reference_samples="", touch_samples="", reference_duration_seconds="",
                   touch_duration_seconds="", automatically_excluded=False)
        try:
            events = read_csv(marker_path) if marker_path.is_file() else []
            selected, selection_reason = select_confirmed_events(
                events, marker_name, row["marker_sha256"], corrections.get("marker_selections", []))
            row.update(resolve_intervals(selected, float(headers[name]["duration_seconds"])))
            row["marker_selection_reason"] = selection_reason
            row["ignored_marker_events"] = len(events) - len(selected)
        except (ValueError, KeyError) as error:
            row["timing_reason"] = str(error)
        rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "trial_timing_private.csv", rows, list(rows[0]))
    unresolved = [r for r in rows if r["timing_status"] == "unresolved"]
    fallback = [r for r in rows if r["timing_status"] == "nominal_fallback_resolved"]
    write_csv(output / "unresolved_timing_private.csv", unresolved, list(rows[0]))
    write_csv(output / "nominal_fallback_private.csv", fallback, list(rows[0]))
    summary = dict(trials=len(rows), marker_resolved=sum(r["timing_status"] == "marker_resolved" for r in rows),
                   nominal_fallback_resolved=len(fallback), unresolved=len(unresolved),
                   confirmed_marker_selections=sum(bool(r["marker_selection_reason"]) for r in rows),
                   corrections_sha256=hashlib.sha256(corrections_path.read_bytes()).hexdigest() if corrections_path else None,
                   nominal_fallback_applied=bool(fallback), automatically_excluded=0, sample_rate_hz=128,
                   primary_timing="touch marker to stop marker; preceding up to 4 seconds as reference",
                   missing_marker_policy="Investigator-confirmed reference [0,4) s and touch [4,14) s for incomplete pairs; ambiguous pairs unresolved unless an exact hash-bound event selection is confirmed",
                   sample_boundary_rule="ceil(seconds * 128), half-open sample intervals",
                   input_manifest_sha256=hashlib.sha256((audit / "trial_matches_private.csv").read_bytes()).hexdigest())
    (output / "timing_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if unresolved else 0
