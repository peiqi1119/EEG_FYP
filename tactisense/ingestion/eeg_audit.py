"""Read-only export inventory and provisional questionnaire/EEG matching."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


EEG_CHANNELS = ("AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2",
                "P8", "T8", "FC6", "F4", "F8", "AF4")


def normalise_name(text):
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def apply_recording_correction(row, corrections):
    """Only apply confirmed labels to the exact original file and contents."""
    matches = [c for c in corrections if c["source_file"] == row["source_file"]]
    if not matches:
        return ""
    if len(matches) != 1:
        raise ValueError("Multiple corrections for one recording")
    correction = matches[0]
    if correction["sha256"] != row["sha256"] or correction["expected_object_code"] != row["object_code"]:
        raise ValueError("Confirmed correction no longer matches source contents/label")
    if correction["object_code"] not in {f"O{i:02d}" for i in range(1, 9)}:
        raise ValueError("Invalid confirmed object code")
    row["object_code"] = correction["object_code"]
    return correction["reason"]


def parse_filename(name):
    match = re.fullmatch(
        r"(?P<prefix>[^_]+)_(?P<object_token>obj|ob)(?P<object>[1-8])_"
        r"(?P<condition>blindfold|eyesOpen|eyeOpen)_EPOCX_[^_]+_"
        r"(?P<timestamp>.+)\.edf", name, re.I)
    if not match:
        raise ValueError("Unrecognised primary EEG filename")
    fields = match.groupdict()
    timestamp = re.sub(r"([+-]\d{2})\.(\d{2})$", r"\1\2", fields["timestamp"])
    return dict(prefix=fields["prefix"], object_code=f"O{int(fields['object']):02d}",
                condition="blindfolded" if fields["condition"].casefold() == "blindfold" else "eyes_open",
                timestamp=datetime.strptime(timestamp, "%Y.%m.%dT%H.%M.%S%z").isoformat(),
                filename_variant=fields["object_token"] != "obj" or fields["condition"] == "eyeOpen")


def read_edf_header(path):
    """Inspect only EDF headers, not signal quality; exact channel selection."""
    with path.open("rb") as stream:
        fixed = stream.read(256)
        if len(fixed) != 256:
            raise ValueError("Truncated EDF fixed header")
        header_bytes = int(fixed[184:192])
        records = int(fixed[236:244])
        record_seconds = float(fixed[244:252])
        count = int(fixed[252:256])
        if count <= 0 or record_seconds <= 0 or records < 0:
            raise ValueError("Invalid/unknown EDF record structure")
        signals = stream.read(256 * count)
        if len(signals) != 256 * count or header_bytes != 256 * (count + 1):
            raise ValueError("Invalid/truncated EDF signal header")

    def strings(offset, width):
        return [signals[offset * count + i * width:offset * count + (i + 1) * width]
                .decode("ascii").strip() for i in range(count)]

    labels = strings(0, 16)
    units = strings(96, 8)
    samples = [int(s) for s in strings(216, 8)]
    missing = [label for label in EEG_CHANNELS if labels.count(label) != 1]
    eeg_indices = [labels.index(label) for label in EEG_CHANNELS if labels.count(label) == 1]
    rates = sorted({samples[i] / record_seconds for i in eeg_indices})
    eeg_units = sorted({units[i] for i in eeg_indices})
    expected_bytes = header_bytes + records * 2 * sum(samples)
    return dict(duration_seconds=records * record_seconds, signal_count=count,
                eeg_rates_hz=";".join(str(r) for r in rates),
                eeg_units=";".join(eeg_units), missing_eeg_channels=";".join(missing),
                payload_size_valid=path.stat().st_size == expected_bytes,
                eeg_header_valid=not missing and rates == [128.0] and
                all(unit in ("uV", "µV") for unit in eeg_units) and bool(eeg_units))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(raw, questionnaires, output, corrections_path=None):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Audit output is not empty; choose a new --output")
    participants = read_csv(questionnaires / "participants_private.csv")
    ratings = read_csv(questionnaires / "ratings.csv")
    corrections = json.loads(corrections_path.read_text(encoding="utf-8")) if corrections_path else {}
    lookup = defaultdict(list)
    for person in participants:
        label = re.sub(r"^Questionnaire[\s_-]*", "", Path(person["source_document"]).stem, flags=re.I)
        lookup[normalise_name(label)].append(person["participant_id"])
    alias_prefixes = set()
    correction_audit = []
    for alias in corrections.get("participant_aliases", []):
        candidates = [p for p in participants if p["source_sha256"] == alias["questionnaire_sha256"]]
        prefix = normalise_name(alias["eeg_prefix"])
        if len(candidates) != 1 or prefix in lookup:
            raise ValueError("Confirmed alias is ambiguous or its questionnaire hash changed")
        lookup[prefix] = [candidates[0]["participant_id"]]
        alias_prefixes.add(prefix)
        correction_audit.append(dict(kind="participant_alias", source_file=alias["eeg_prefix"],
                                     original_value=alias["eeg_prefix"],
                                     corrected_value=candidates[0]["participant_id"], reason=alias["reason"]))
    files = sorted(p for p in raw.iterdir() if p.is_file())
    if not files:
        raise ValueError("No raw exports found")
    inventory, duplicates, recordings, findings = [], [], [], []

    def finding(category, source="", detail=""):
        findings.append(dict(category=category, source_file=source, detail=detail))

    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        canonical = re.sub(r" \(\d+\)(?=\.[^.]+$)", "", path.name)
        is_copy = canonical != path.name
        metadata = bool(re.search(r"\.md\.edf$", canonical, re.I))
        role = ("metadata_edf" if metadata else "primary_edf") if path.suffix == ".edf" else (
            "markers" if canonical.endswith("_intervalMarker.csv") else
            "metadata_json" if path.suffix == ".json" else "other")
        inventory.append(dict(source_file=path.name, role=role, bytes=path.stat().st_size,
                              sha256=digest, copy_suffix=is_copy))
        if is_copy:
            target = raw / canonical
            same = target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == digest
            duplicates.append(dict(source_file=path.name, canonical_file=canonical,
                                   byte_identical=same, sha256=digest))
            if not same:
                finding("copy_content_differs_or_target_missing", path.name)
        if role != "primary_edf" or is_copy:
            continue
        row = dict(source_file=path.name, sha256=digest)
        try:
            row.update(parse_filename(path.name))
            row.update(read_edf_header(path))
        except (ValueError, UnicodeError, OSError) as error:
            finding("recording_parse_error", path.name, str(error))
            recordings.append(row)
            continue
        row["original_object_code"] = row["object_code"]
        row["object_correction_reason"] = apply_recording_correction(
            row, corrections.get("recording_corrections", []))
        if row["object_correction_reason"]:
            correction_audit.append(dict(kind="object_label", source_file=path.name,
                                         original_value=row["original_object_code"],
                                         corrected_value=row["object_code"], reason=row["object_correction_reason"]))
        candidates = lookup.get(normalise_name(row["prefix"]), [])
        row["participant_id"] = candidates[0] if len(candidates) == 1 else ""
        row["identity_status"] = "provisional_exact_normalised_name" if row["participant_id"] else "unresolved"
        if normalise_name(row["prefix"]) in alias_prefixes:
            row["identity_status"] = "investigator_confirmed_alias"
        if not row["participant_id"]:
            finding("unresolved_identity", path.name, row["prefix"])
        if row["filename_variant"]:
            finding("filename_variant_review", path.name, "Candidate parsing only; confirm object/condition spelling")
        if not row["eeg_header_valid"] or not row["payload_size_valid"]:
            finding("invalid_edf_header_or_payload", path.name)
        if row["duration_seconds"] < 14 or row["duration_seconds"] > 25:
            finding("duration_review", path.name, str(row["duration_seconds"]))
        marker_path = path.with_name(path.stem + "_intervalMarker.csv")
        marker_rows = read_csv(marker_path) if marker_path.exists() else []
        touches = [r for r in marker_rows if r.get("type", "").casefold() == "touch"]
        stops = [r for r in marker_rows if r.get("type", "").casefold() == "stop"]
        row["touch_marker_count"], row["stop_marker_count"] = len(touches), len(stops)
        row["touch_latency"] = touches[0].get("latency", "") if len(touches) == 1 else ""
        row["stop_latency"] = stops[0].get("latency", "") if len(stops) == 1 else ""
        if len(touches) != 1 or len(stops) != 1:
            finding("marker_completeness", path.name, f"touch={len(touches)}, stop={len(stops)}")
        recordings.append(row)

    keyed = defaultdict(list)
    blocks = defaultdict(list)
    for row in recordings:
        if row.get("participant_id"):
            keyed[(row["participant_id"], row["condition"], row["object_code"])].append(row)
            blocks[(row["participant_id"], row["condition"])].append(row)
    for block in blocks.values():
        for position, row in enumerate(sorted(block, key=lambda r: r["timestamp"]), 1):
            row["timestamp_position"] = position
    joined = []
    for rating in ratings:
        candidates = keyed[(rating["participant_id"], rating["condition"], rating["object_code"])]
        row = dict(rating, eeg_source_file="", eeg_sha256="", timestamp_position="", match_status="unmatched")
        if len(candidates) == 1:
            candidate = candidates[0]
            row.update(eeg_source_file=candidate["source_file"], eeg_sha256=candidate["sha256"],
                       timestamp_position=candidate["timestamp_position"], match_status="provisional_name_match")
            if candidate["filename_variant"]:
                row["match_status"] = "filename_variant_review"
            if int(rating["trial_position"]) != candidate["timestamp_position"]:
                finding("presentation_order_disagrees_with_timestamp", candidate["source_file"],
                        f"Questionnaire position {rating['trial_position']}; export timestamp position {candidate['timestamp_position']}")
        elif candidates:
            row["match_status"] = "multiple_recordings_review"
        joined.append(row)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "applied_corrections_private.csv", correction_audit,
              ["kind", "source_file", "original_value", "corrected_value", "reason"])
    write_csv(output / "export_inventory_private.csv", inventory,
              ["source_file", "role", "bytes", "sha256", "copy_suffix"])
    write_csv(output / "copy_comparison_private.csv", duplicates,
              ["source_file", "canonical_file", "byte_identical", "sha256"])
    write_csv(output / "recordings_private.csv", recordings,
              ["source_file", "sha256", "prefix", "object_code", "original_object_code", "object_correction_reason",
               "condition", "timestamp", "filename_variant",
               "duration_seconds", "signal_count", "eeg_rates_hz", "eeg_units", "missing_eeg_channels",
               "payload_size_valid", "eeg_header_valid", "participant_id", "identity_status",
               "touch_marker_count", "stop_marker_count", "touch_latency", "stop_latency", "timestamp_position"])
    write_csv(output / "trial_matches_private.csv", joined,
              [*ratings[0], "eeg_source_file", "eeg_sha256", "timestamp_position", "match_status"])
    write_csv(output / "audit_findings_private.csv", findings, ["category", "source_file", "detail"])
    summary = dict(exports=len(inventory), primary_noncopy_recordings=len(recordings),
                   copy_suffixed_exports=len(duplicates),
                   byte_identical_copies=sum(r["byte_identical"] for r in duplicates),
                   match_counts=dict(Counter(r["match_status"] for r in joined)),
                   finding_counts=dict(Counter(r["category"] for r in findings)),
                   applied_corrections=len(correction_audit),
                   corrections_sha256=hashlib.sha256(corrections_path.read_bytes()).hexdigest() if corrections_path else None,
                   all_matches_provisional=True, signal_quality_assessed=False,
                   source_files_modified=False)
    (output / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if findings else 0
