"""Extract questionnaire ratings locally; no EEG preprocessing is performed."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


from tactisense.paths import ROOT
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
DIMENSIONS = {
    "fear": "How fearful did you feel while touching the object?",
    "stress": "How stressed did you feel while touching the object?",
    "relaxation": "How relaxed did you feel while touching the object?",
    "liking": "How much did you like the tactile experience?",
    "pleasantness": "How pleasant was the tactile experience?",
    "comfort": "How comfortable was the tactile experience?",
}
CONDITIONS = ("blindfolded", "eyes_open")
# Source-specific responses and hashes belong in ignored local storage, not Git.
def load_confirmed_ratings(path):
    if not path.exists():
        return {}
    entries = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for entry in entries:
        key = (entry["source_sha256"], entry["table_number"], entry["dimension"], entry["raw_rating"])
        value = entry["confirmed_rating"]
        if key in result or type(value) is not int or not 0 <= value <= 5 or key[2] not in DIMENSIONS:
            raise ValueError("Invalid or duplicate private rating confirmation")
        result[key] = value
    return result


CONFIRMED_RATINGS = load_confirmed_ratings(ROOT / "data" / "rating_confirmations_private.json")


def text_of(node):
    return "".join(node.itertext()) if node.tag == W + "t" else "".join(
        part.text or "" for part in node.iter(W + "t")
    )


def normalise(text):
    return " ".join(text.split()).casefold()


def parse_rating(text):
    """Accept only a single integer 0–5 surrounded by form underscores/space."""
    cleaned = text.strip().strip("_").strip()
    return int(cleaned) if re.fullmatch(r"[0-5]", cleaned) else None


def resolve_rating(text, source_hash, table_number, dimension):
    key = (source_hash, table_number, dimension, text)
    if key in CONFIRMED_RATINGS:
        return CONFIRMED_RATINGS[key], "investigator_confirmed_note_ignored"
    value = parse_rating(text)
    return value, "parsed" if value is not None else "needs_review"


def extract_document(path, participant_id, source_document):
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    body = root.find(W + "body")
    if body is None:
        raise ValueError("Missing Word document body")
    trials, audit, issues = [], [], []
    condition, object_code = "", ""
    positions = Counter()
    table_number = 0
    question_lookup = {normalise(q): dim for dim, q in DIMENSIONS.items()}

    def issue(message, table="", dimension=""):
        issues.append(dict(participant_id=participant_id,
                           source_document=source_document, source_table=table,
                           dimension=dimension, issue=message))

    for node in body:
        if node.tag == W + "p":
            text = text_of(node)
            # A section heading establishes the block, not a checkbox glyph.
            if re.search(r"Section\s+[BC]\s*:", text, re.I):
                if re.search(r"blindfold|eyes\s*closed", text, re.I):
                    condition = "blindfolded"
                elif re.search(r"eyes\s*open", text, re.I):
                    condition = "eyes_open"
                else:
                    condition = ""
                    issue("Unrecognised condition section")
                object_code = ""
            match = re.search(r"Object\s*Code\s*:\s*(.*)", text, re.I)
            if match:
                if object_code:
                    issue("Object code replaced before a rating table")
                cleaned = match.group(1).strip().strip("_").strip()
                if re.fullmatch(r"(?:O)?[1-8]", cleaned, re.I):
                    object_code = f"O{int(cleaned.lstrip('Oo')):02d}"
                else:
                    object_code = ""
                    issue("Missing or ambiguous object code")
        elif node.tag == W + "tbl":
            table_number += 1
            rows = node.findall(W + "tr")
            cells = [[text_of(c) for c in row.findall(W + "tc")] for row in rows]
            # Do not silently treat unrelated tables as questionnaires.
            if not any(len(c) >= 2 and normalise(c[1]) in question_lookup for c in cells):
                issue("Unrecognised table; manual review required", table_number)
                object_code = ""
                continue
            positions[condition] += 1
            trial = dict(participant_id=participant_id, condition=condition,
                         trial_position=positions[condition], object_code=object_code,
                         **{dim: None for dim in DIMENSIONS})
            trial.update(source_document=source_document, source_table=table_number,
                         source_sha256=source_hash)
            if not condition or not object_code:
                issue("Rating table lacks verified condition/object context", table_number)
            seen = Counter()
            for row_number, values in enumerate(cells, 1):
                if len(values) >= 2 and normalise(values[1]) == "question":
                    continue
                dim = question_lookup.get(normalise(values[1])) if len(values) >= 2 else None
                if dim is None or len(values) != 3:
                    issue("Unrecognised or malformed question row", table_number)
                    continue
                seen[dim] += 1
                value, resolution = resolve_rating(values[2], source_hash, table_number, dim)
                audit.append(dict(participant_id=participant_id, condition=condition,
                                  trial_position=positions[condition], object_code=object_code,
                                  dimension=dim, raw_rating=values[2], parsed_rating=value,
                                  resolution=resolution,
                                  source_document=source_document, source_table=table_number,
                                  source_row=row_number))
                if seen[dim] == 1:
                    trial[dim] = value
                else:
                    trial[dim] = None
                    issue("Duplicate question; rating left missing", table_number, dim)
                if value is None:
                    issue("Missing or invalid rating; not imputed", table_number, dim)
            for dim in DIMENSIONS:
                if not seen[dim]:
                    issue("Missing question", table_number, dim)
            trial["validation_status"] = "needs_review" if any(
                i["source_table"] == table_number for i in issues
            ) else "parsed_not_manually_verified"
            trials.append(trial)
            object_code = ""

    for block in CONDITIONS:
        block_trials = [t for t in trials if t["condition"] == block]
        codes = Counter(t["object_code"] for t in block_trials)
        if len(block_trials) != 8 or codes != Counter(f"O{i:02d}" for i in range(1, 9)):
            issue(f"{block}: expected eight unique objects O01–O08")
    if issues:
        # Even a document-level context/coverage error must be visible on every row.
        for trial in trials:
            trial["validation_status"] = "needs_review"
    return trials, audit, issues


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(source, output):
    documents = sorted(p for p in source.rglob("*.docx") if not p.name.startswith("~$"))
    if not documents:
        raise ValueError("No questionnaire DOCX files found")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is not empty; choose a new --output to preserve previous results")
    trials, audit, issues, participants = [], [], [], []
    for number, document in enumerate(documents, 1):
        participant_id = f"P{number:03d}"
        relative = document.relative_to(source).as_posix()
        participants.append(dict(participant_id=participant_id, source_document=relative,
                                 source_sha256=hashlib.sha256(document.read_bytes()).hexdigest()))
        try:
            t, a, i = extract_document(document, participant_id, relative)
            trials.extend(t)
            audit.extend(a)
            issues.extend(i)
        except (OSError, ValueError, ET.ParseError, KeyError) as error:
            issues.append(dict(participant_id=participant_id, source_document=relative,
                               source_table="", dimension="", issue=f"Document could not be parsed: {type(error).__name__}"))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "ratings.csv", trials,
              ["participant_id", "condition", "trial_position", "object_code", *DIMENSIONS,
               "source_document", "source_table", "source_sha256", "validation_status"])
    write_csv(output / "rating_source_audit.csv", audit,
              ["participant_id", "condition", "trial_position", "object_code", "dimension",
               "raw_rating", "parsed_rating", "resolution", "source_document", "source_table", "source_row"])
    write_csv(output / "participants_private.csv", participants,
              ["participant_id", "source_document", "source_sha256"])
    write_csv(output / "extraction_issues.csv", issues,
              ["participant_id", "source_document", "source_table", "dimension", "issue"])
    summary = dict(documents=len(documents), trials=len(trials),
                   rating_cells=len(audit), valid_rating_cells=sum(a["parsed_rating"] is not None for a in audit),
                   issues=len(issues), confirmed_rating_cells=sum(
                       a["resolution"] == "investigator_confirmed_note_ignored" for a in audit),
                   condition_counts=dict(Counter(t["condition"] for t in trials)),
                   manually_verified=False, eeg_matched=False,
                   participant_id_policy="Assigned by sorted relative DOCX path; freeze participants_private.csv before EEG matching. Adding/renaming source files may change IDs.")
    (output / "extraction_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if issues else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["extract-questionnaires", "audit-eeg", "screen-eeg", "plan-timing", "pilot-preprocessing", "prepare-review", "assess-retention", "screen-pilot-artifacts", "prepare-eeg-provisional", "handle-artifacts-auto", "prepare-all-data", "extract-eeg-features", "prepare-analysis-dataset", "describe-dataset", "test-questionnaire-objects", "test-questionnaire-condition-gender", "fit-eeg-factorial", "check-eeg-sensitivity", "test-eeg-rating-associations", "evaluate-eeg-ml", "explore-eeg-ml", "prepare-prototype-model", "prepare-selected-prototype-model", "serve-prototype"])
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--questionnaires", type=Path,
                        default=ROOT / "data" / "derived" / "questionnaires_v2")
    parser.add_argument("--corrections", type=Path,
                        default=ROOT / "data" / "audit_corrections_private.json")
    parser.add_argument("--audit", type=Path, default=ROOT / "data" / "derived" / "eeg_audit_v4")
    parser.add_argument("--timing", type=Path, default=ROOT / "data" / "derived" / "eeg_timing_v3" / "trial_timing_private.csv")
    parser.add_argument("--quality", type=Path, default=ROOT / "data" / "derived" / "eeg_quality_markers_v3")
    parser.add_argument("--pilot", type=Path, default=ROOT / "data" / "derived" / "preprocessing_pilot")
    parser.add_argument("--prepared", type=Path, default=ROOT / "data" / "derived" / "provisional_preprocessing_v1")
    parser.add_argument("--prior-handling", type=Path, default=ROOT / "data" / "derived" / "automated_artifact_handling_v1")
    parser.add_argument("--annotations", type=Path, default=ROOT / "data" / "derived" / "pilot_review" / "review_annotations.json")
    args = parser.parse_args()
    try:
        if args.command == "explore-eeg-ml":
            from tactisense.ml.eeg_ml_exploration import run, DEFAULT_OUTPUT
            return run(ROOT / "data" / "derived" / "ACTIVE_ANALYSIS.json", args.output or DEFAULT_OUTPUT, args.workers)
        if args.command == "prepare-prototype-model":
            from tactisense.ml.prototype_model import train, DEFAULT_MODEL
            return train(ROOT / "data" / "derived" / "ACTIVE_ANALYSIS.json", args.output or args.model or DEFAULT_MODEL)
        if args.command == "prepare-selected-prototype-model":
            from tactisense.ml.prototype_ocular_model import train, DEFAULT_MODEL
            train(args.output or args.model or DEFAULT_MODEL)
            return 0
        if args.command == "serve-prototype":
            from tactisense.app.streamlit_launcher import serve
            from tactisense.ml.prototype_selected_model import DEFAULT_MODEL
            return serve(args.model or DEFAULT_MODEL,args.port)
        if args.command == "evaluate-eeg-ml":
            from tactisense.ml.eeg_ml import run as evaluate_ml
            return evaluate_ml(ROOT / "data" / "derived" / "ACTIVE_ANALYSIS.json",
                               ROOT / "Report" / "RDS_TEOPEIQI_FYP I.docx",
                               args.output or ROOT / "data" / "derived" / "ml_all_data_v1")
        if args.command == "test-eeg-rating-associations":
            from tactisense.analysis.eeg_rating_associations import run as test_associations
            return test_associations(ROOT / "data" / "derived" / "ACTIVE_ANALYSIS.json",
                                     ROOT / "Report" / "RDS_TEOPEIQI_FYP I.docx",
                                     args.output or ROOT / "data" / "derived" / "eeg_rating_associations_all_data_v1")
        if args.command == "check-eeg-sensitivity":
            from tactisense.analysis.eeg_sensitivity import run as check_sensitivity
            return check_sensitivity(ROOT / "data" / "derived" / "ACTIVE_ANALYSIS.json",
                                     args.output or ROOT / "data" / "derived" / "eeg_sensitivity_all_data_v1")
        if args.command == "fit-eeg-factorial":
            from tactisense.analysis.eeg_mixed_models import run as fit_factorial
            return fit_factorial(ROOT / "data" / "derived" / "ACTIVE_ANALYSIS.json",
                                 ROOT / "Report" / "RDS_TEOPEIQI_FYP I.docx",
                                 args.output or ROOT / "data" / "derived" / "eeg_factorial_all_data_v2")
        if args.command == "test-questionnaire-condition-gender":
            from tactisense.analysis.eeg_condition_gender import run as test_condition_gender
            return test_condition_gender(ROOT / "data" / "derived" / "ACTIVE_ANALYSIS.json",
                                         ROOT / "Report" / "RDS_TEOPEIQI_FYP I.docx",
                                         args.output or ROOT / "data" / "derived" / "questionnaire_condition_gender_v1")
        if args.command == "test-questionnaire-objects":
            from tactisense.analysis.eeg_rq1 import run as test_objects
            return test_objects(ROOT / "data" / "derived" / "ACTIVE_ANALYSIS.json",
                                ROOT / "Report" / "RDS_TEOPEIQI_FYP I.docx",
                                args.output or ROOT / "data" / "derived" / "rq1_questionnaire_objects_v1")
        if args.command == "describe-dataset":
            from tactisense.analysis.eeg_descriptives import run as describe_dataset
            return describe_dataset(ROOT / "data" / "derived" / "ACTIVE_ANALYSIS.json",
                                    args.output or ROOT / "data" / "derived" / "descriptives_all_data_v1")
        if args.command == "prepare-analysis-dataset":
            from tactisense.features.eeg_dataset import run as prepare_dataset
            return prepare_dataset(ROOT / "data" / "derived" / "ACTIVE_ANALYSIS.json", args.questionnaires,
                                   args.source or ROOT / "data" / "questionnaire",args.audit,
                                   ROOT / "data" / "raw_eeg",ROOT / "data" / "rating_confirmations_private.json",
                                   args.output or ROOT / "data" / "derived" / "analysis_dataset_all_data_v1")
        if args.command == "extract-eeg-features":
            from tactisense.features.eeg_features import run as extract_features
            return extract_features(ROOT / "data" / "derived" / "ACTIVE_ANALYSIS.json",
                                    args.output or ROOT / "data" / "derived" / "eeg_features_all_data_v1")
        if args.command == "prepare-all-data":
            from tactisense.preprocessing.eeg_all_data import run as prepare_all_data
            return prepare_all_data(args.prepared,args.prior_handling,
                                    args.output or ROOT / "data" / "derived" / "all_data_analysis_v1")
        if args.command == "handle-artifacts-auto":
            from tactisense.preprocessing.eeg_automated import run as handle_artifacts_auto
            return handle_artifacts_auto(args.prepared,args.pilot,args.quality,
                                         args.output or ROOT / "data" / "derived" / "automated_artifact_handling_v1")
        if args.command == "prepare-eeg-provisional":
            from tactisense.preprocessing.eeg_batch import run as prepare_eeg_provisional
            return prepare_eeg_provisional(args.source or ROOT / "data" / "raw_eeg", args.audit, args.timing,
                                           args.output or ROOT / "data" / "derived" / "provisional_preprocessing_v1")
        if args.command == "screen-pilot-artifacts":
            from tactisense.preprocessing.eeg_artifacts import run as screen_pilot_artifacts
            return screen_pilot_artifacts(args.pilot, args.timing,
                                          args.output or ROOT / "data" / "derived" / "pilot_amplitude_screen")
        if args.command == "prepare-review":
            from tactisense.preprocessing.eeg_review import prepare
            return prepare(args.pilot, args.timing, args.output or ROOT / "data" / "derived" / "pilot_review")
        if args.command == "assess-retention":
            from tactisense.preprocessing.eeg_review import assess
            return assess(args.pilot, args.timing, args.annotations,
                          args.output or ROOT / "data" / "derived" / "pilot_retention")
        if args.command == "pilot-preprocessing":
            from tactisense.preprocessing.eeg_pilot import run as pilot_preprocessing
            return pilot_preprocessing(args.source or ROOT / "data" / "raw_eeg", args.audit,
                                       args.quality, args.timing,
                                       args.output or ROOT / "data" / "derived" / "preprocessing_pilot")
        if args.command == "plan-timing":
            from tactisense.ingestion.eeg_timing import run as plan_timing
            return plan_timing(args.source or ROOT / "data" / "raw_eeg", args.audit,
                               args.output or ROOT / "data" / "derived" / "eeg_timing_v3", args.corrections)
        if args.command == "screen-eeg":
            from tactisense.preprocessing.eeg_quality import run as screen_eeg
            return screen_eeg(args.source or ROOT / "data" / "raw_eeg", args.audit,
                              args.output or ROOT / "data" / "derived" / "eeg_quality_markers_v3", args.timing)
        if args.command == "audit-eeg":
            from tactisense.ingestion.eeg_audit import run as audit_eeg
            return audit_eeg(args.source or ROOT / "data" / "raw_eeg", args.questionnaires,
                             args.output or ROOT / "data" / "derived" / "eeg_audit", args.corrections)
        return run(args.source or ROOT / "data" / "questionnaire",
                   args.output or ROOT / "data" / "derived" / "questionnaires")
    except (OSError, ValueError) as error:
        parser.exit(2, f"Extraction stopped: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
