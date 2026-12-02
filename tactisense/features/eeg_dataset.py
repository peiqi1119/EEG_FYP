"""Source-cell verification and one-to-one all-data feature/target snapshot.

This is computational verification of saved Word XML, not a human visual review.
No artifact repair, exclusions, statistics or model fitting are performed.
"""

from collections import Counter
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.ingestion.eeg_audit import read_csv, write_csv
from tactisense.features.eeg_features import FEATURES
from tactisense.ingestion.questionnaires import CONDITIONS, DIMENSIONS, W, load_confirmed_ratings


def indexed(rows, fields):
    result = {}
    for row in rows:
        key = tuple(str(row[field]) for field in fields)
        if key in result:
            raise ValueError(f"Duplicate key in {fields}")
        result[key] = row
    return result


def trial_id(row):
    return f"{row['participant_id']}_{row['condition']}_T{int(row['trial_position']):02d}_{row['object_code']}"


def xml_text(node):
    return ''.join(part.text or '' for part in node.iter(W + 't'))


def verify_document(path, participant, rating_rows, audit_rows, confirmations):
    """Independently walk source tables/context; do not call the extractor."""
    digest = sha(path)
    if digest != participant['source_sha256']:
        raise ValueError("Questionnaire source changed")
    ratings = indexed(rating_rows, ['source_table'])
    audit = indexed(audit_rows, ['source_table', 'dimension'])
    with ZipFile(path) as document:
        body = ET.fromstring(document.read('word/document.xml')).find(W + 'body')
    if body is None:
        raise ValueError("Missing document body")
    condition = None
    object_code = None
    positions = Counter()
    table = 0
    checks = []
    for node in body:
        if node.tag == W + 'p':
            text = xml_text(node)
            if re.search(r'Section\s+[BC]\s*:', text, re.I):
                if re.search(r'blindfold|eyes\s*closed', text, re.I):
                    condition = 'blindfolded'
                elif re.search(r'eyes\s*open', text, re.I):
                    condition = 'eyes_open'
                else:
                    raise ValueError("Unrecognised source condition")
                object_code = None
            if re.search(r'Object\s*Code\s*:', text, re.I):
                value = re.split(r'Object\s*Code\s*:', text, flags=re.I)[1].strip().strip('_').strip()
                if object_code is not None or not re.fullmatch(r'[Oo]?[1-8]', value):
                    raise ValueError("Ambiguous source object context")
                object_code = f"O{int(value.lstrip('Oo')):02d}"
        elif node.tag == W + 'tbl':
            table += 1
            positions[condition] += 1
            rating = ratings.get((str(table),))
            context = dict(participant_id=participant['participant_id'], condition=condition,
                           trial_position=str(positions[condition]), object_code=object_code,
                           source_document=participant['source_document'], source_table=str(table))
            if rating is None or any(str(rating[key]) != str(value) for key,value in context.items()):
                raise ValueError("Source condition/object/order differs from extracted row")
            if rating['source_sha256'] != digest or rating['validation_status'] != 'parsed_not_manually_verified':
                raise ValueError("Extracted source hash/status differs")
            rows = [[xml_text(cell) for cell in row.findall(W+'tc')] for row in node.findall(W+'tr')]
            if len(rows) != 7 or rows[0] != ['No.', 'Question', 'Rating']:
                raise ValueError("Unexpected questionnaire table layout")
            # Explicit fixed six-row questionnaire order is a second check against
            # the extractor's question-text lookup. Never infer dimensions by value.
            for number, (dimension, question) in enumerate(DIMENSIONS.items(), 2):
                cells = rows[number-1]
                if len(cells) != 3 or cells[0].strip() != str(number-1) or ' '.join(cells[1].split()) != question:
                    raise ValueError("Question number/text/order changed")
                raw = cells[2]
                entry = audit.get((str(table), dimension))
                if entry is None or any(str(entry[k]) != str(v) for k,v in context.items()):
                    raise ValueError("Source-cell audit context differs")
                if entry['source_row'] != str(number) or entry['raw_rating'] != raw:
                    raise ValueError("Source-cell location/raw text differs")
                key = (digest, table, dimension, raw)
                cleaned = raw.strip().strip('_').strip()
                if key in confirmations:
                    value = confirmations[key]
                    resolution = 'investigator_confirmed_note_ignored'
                elif re.fullmatch('[0-5]', cleaned):
                    value = int(cleaned)
                    resolution = 'parsed'
                else:
                    raise ValueError("Unconfirmed or missing rating; never impute")
                if (rating[dimension] != str(value) or entry['parsed_rating'] != str(value)
                    or entry['resolution'] != resolution):
                    raise ValueError("Saved rating does not match source/confirmation")
                checks.append(dict(**context, dimension=dimension, source_row=number,
                                   source_sha256=digest, rating=value, resolution=resolution,
                                   verification='source_xml_exact_match', manually_verified=False))
            object_code = None
    if table != len(ratings) or len(checks) != len(audit) or object_code is not None:
        raise ValueError("Source tables/audit coverage differs")
    if positions != Counter({c:8 for c in CONDITIONS}):
        raise ValueError("Incomplete source condition coverage")
    for c in CONDITIONS:
        if {r['object_code'] for r in rating_rows if r['condition']==c} != {f'O{n:02d}' for n in range(1,9)}:
            raise ValueError("Incomplete source object coverage")
    return checks


def join_rows(ratings, matches, features, metadata, participants):
    """Strict one-to-one join by full trial identity, never by row position."""
    lookups = []
    for rows in (ratings, matches):
        mapped = indexed([dict(row, trial_id=trial_id(row)) for row in rows], ['trial_id'])
        lookups.append(mapped)
    feature_map = indexed(features, ['trial_id'])
    meta_map = indexed(metadata, ['trial_id'])
    keys = set(feature_map)
    if not keys or any(set(group) != keys for group in (*lookups,meta_map)):
        raise ValueError("Missing/extra trials in feature/rating/matching tables")
    people = indexed(participants, ['participant_id'])
    primary = [f'delta_{name}' for name in FEATURES]
    predictors, targets, context = [], [], []
    for feature in features:
        identifier = feature['trial_id']
        rating, match = (mapping[(identifier,)] for mapping in lookups)
        meta = meta_map[(identifier,)]
        person = people.get((rating['participant_id'],))
        if person is None or any(rating[k] != person[k] for k in ('source_document','source_sha256')):
            raise ValueError("Participant mapping differs")
        for field in ('participant_id','condition','trial_position','object_code'):
            if str(meta[field]) != str(rating[field]):
                raise ValueError("Feature metadata identity differs")
        if any(match[field] != rating[field] for field in rating):
            raise ValueError("Matching audit differs from current rating data")
        if (match['match_status'] not in ('provisional_name_match','filename_variant_review')
            or match['timestamp_position'] != rating['trial_position']
            or match['eeg_sha256'] != meta['source_sha256']
            or meta['included_for_all_data_analysis'] != 'True'):
            raise ValueError("EEG source/order/inclusion differs")
        expected_columns = {'trial_id'} | {f'{p}_{name}' for p in ('reference','touch','delta') for name in FEATURES}
        if set(feature) != expected_columns:
            raise ValueError("Unexpected feature schema; no metadata/target predictors")
        numeric = {key:float(feature[key]) for key in expected_columns-{'trial_id'}}
        if not np.isfinite(list(numeric.values())).all():
            raise ValueError("Non-finite features; do not drop trials")
        if any(numeric[f'delta_{k}'] != numeric[f'touch_{k}']-numeric[f'reference_{k}'] for k in FEATURES):
            raise ValueError("Feature difference mismatch")
        values = {}
        for dimension in DIMENSIONS:
            if not re.fullmatch('[0-5]', rating[dimension]):
                raise ValueError("Invalid target; do not impute")
            values[dimension] = int(rating[dimension])
        folder = Path(person['source_document']).parts[0]
        gender = {'Female Subject':'female','Male Subject':'male'}.get(folder)
        if gender is None:
            raise ValueError("Unrecognised source-folder gender; do not infer from name")
        predictors.append(dict(trial_id=identifier, **{key:numeric[key] for key in primary}))
        targets.append(dict(trial_id=identifier, **values))
        context.append(dict(meta, gender=gender, gender_source='questionnaire_source_folder',
                            questionnaire_source_sha256=rating['source_sha256'], source_table=rating['source_table'],
                            original_match_status=match['match_status'],
                            source_verification='source_xml_exact_match', manually_verified=False))
    return predictors, targets, context


def run(active, questionnaires, source, audit, raw, confirmations_path, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Dataset output is not empty; choose a new --output")
    pointer = json.loads(active.read_text(encoding='utf-8'))
    if pointer['active_policy_id'] != 'all_collected_trials_v1' or pointer['quality_flags_exclude_trials']:
        raise ValueError("Expected all-data active policy")
    feature_path = active.parent/pointer['features']
    schema_path = active.parent/pointer['feature_schema']
    manifest_path = active.parent/pointer['all_trials_manifest']
    for path,key in ((feature_path,'features_sha256'),(schema_path,'feature_schema_sha256'),
                     (manifest_path,'all_trials_sha256')):
        if sha(path) != pointer[key]:
            raise ValueError("Active source checksum differs")
    feature_summary_path = active.parent/pointer['feature_summary']
    feature_summary = json.loads(feature_summary_path.read_text(encoding='utf-8'))
    metadata_path = feature_path.parent/'metadata_private.csv'
    if (feature_summary['status'] != 'features_complete' or sha(metadata_path) != feature_summary['metadata_sha256']
        or feature_summary['features_sha256'] != sha(feature_path)
        or feature_summary['schema_sha256'] != sha(schema_path)
        or feature_summary['all_trials_sha256'] != sha(manifest_path)):
        raise ValueError("Feature summary/provenance differs")
    schema = json.loads(schema_path.read_text(encoding='utf-8'))
    primary = [f'delta_{name}' for name in FEATURES]
    if schema['primary_predictor_columns'] != primary or schema['metadata_are_predictors']:
        raise ValueError("Unexpected predictor schema")
    participant_path = questionnaires/'participants_private.csv'
    rating_path = questionnaires/'ratings.csv'
    cell_path = questionnaires/'rating_source_audit.csv'
    match_path = audit/'trial_matches_private.csv'
    participants,ratings,cells,matches = [read_csv(p) for p in (participant_path,rating_path,cell_path,match_path)]
    if len(participants)!=22 or len(ratings)!=352 or len(cells)!=2112 or len(matches)!=352:
        raise ValueError("Expected complete 22-person, 352-trial, 2112-cell dataset")
    indexed(participants,['participant_id'])
    indexed(participants,['source_document'])
    known = {r['participant_id'] for r in participants}
    if any(r['participant_id'] not in known for r in ratings+cells):
        raise ValueError("Unknown participant in ratings/audit")
    source_paths = {source/p['source_document'] for p in participants}
    actual_paths = {p for p in source.rglob('*.docx') if not p.name.startswith('~$')}
    if source_paths != actual_paths:
        raise ValueError("Source document coverage changed; keep frozen IDs")
    confirmations = load_confirmed_ratings(confirmations_path)
    checks = []
    for person in participants:
        checks.extend(verify_document(source/person['source_document'],person,
            [r for r in ratings if r['participant_id']==person['participant_id']],
            [r for r in cells if r['participant_id']==person['participant_id']], confirmations))
    features,metadata = read_csv(feature_path),read_csv(metadata_path)
    predictors,targets,context = join_rows(ratings,matches,features,metadata,participants)
    if len(predictors)!=352:
        raise ValueError("Incomplete joined dataset")
    expected_cells = {(p,c,f'O{n:02d}') for p in known for c in CONDITIONS for n in range(1,9)}
    if {(r['participant_id'],r['condition'],r['object_code']) for r in context} != expected_cells:
        raise ValueError("Incomplete joined object/condition coverage")
    gender_counts = Counter()
    for person in participants:
        gender_counts[next(r['gender'] for r in context if r['participant_id']==person['participant_id'])] += 1
    if gender_counts != Counter(female=11,male=11):
        raise ValueError("Demographic counts differ from confirmed collection")
    indexed(matches,['eeg_source_file'])
    for match in matches:
        if sha(raw/match['eeg_source_file']) != match['eeg_sha256']:
            raise ValueError("Original EEG checksum changed")
    # Nothing is emitted until all sources and joins pass. Inputs stay unchanged.
    output.mkdir(parents=True,exist_ok=True)
    tables = {'predictors_private.csv':predictors,'targets_private.csv':targets,
              'analysis_metadata_private.csv':context,'source_verification_private.csv':checks,
              'participants_frozen_private.csv':participants}
    subjective = [dict(trial_id=t['trial_id'],participant_id=m['participant_id'],condition=m['condition'],
                       trial_position=m['trial_position'],object_code=m['object_code'],gender=m['gender'],
                       **{d:t[d] for d in DIMENSIONS}) for t,m in zip(targets,context,strict=True)]
    tables['subjective_private.csv'] = subjective
    for name,rows in tables.items():
        write_csv(output/name,rows,list(rows[0]))
    dataset_schema = dict(primary_predictor_columns=primary,target_columns=list(DIMENSIONS),
        join_key='trial_id',participant_group_column='participant_id',
        primary_predictor_count=140,metadata_are_predictors=False,targets_are_separate=True,
        reference_touch_source_schema_sha256=sha(schema_path),scaling_or_model_fit=False,
        grouping_requirement='Keep every participant entirely within a fold; trial rows are repeated measures',
        manually_verified=False,artifact_free_certification=False)
    (output/'dataset_schema.json').write_text(json.dumps(dataset_schema,indent=2)+'\n',encoding='utf-8')
    tracked = dict(participant_mapping=participant_path,ratings=rating_path,cell_audit=cell_path,
                   matches=match_path,active_manifest=manifest_path,features=feature_path,
                   feature_metadata=metadata_path,feature_schema=schema_path,
                   feature_summary=feature_summary_path,private_confirmations=confirmations_path,
                   verification_code=Path(__file__),extractor_code=Path(__file__).resolve().parents[1]/'ingestion/questionnaires.py')
    provenance = {name:sha(path) for name,path in tracked.items()}
    summary = dict(status='computationally_verified_snapshot',trials=352,participants=22,
        gender_counts=dict(gender_counts),condition_counts=dict(Counter(r['condition'] for r in context)),
        source_cells_checked=len(checks),source_mismatches=0,original_eeg_hashes_checked=len(matches),
        confirmed_annotated_cells=sum(r['resolution']=='investigator_confirmed_note_ignored' for r in checks),
        primary_predictors=140,targets=6,unmatched_trials=0,excluded_trials=0,
        target_missing_counts={d:0 for d in DIMENSIONS},ratings_joined=True,
        source_verification='automated direct Word XML/table/cell comparison; not visual review',
        manually_verified=False,artifact_free_certification=False,
        final_scientific_approval=False,statistics_run=False,ml_run=False,
        snapshot_input_sha256=provenance,
        output_sha256={name:sha(output/name) for name in (*tables,'dataset_schema.json')})
    (output/'dataset_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    report = ['# All-data matched analysis snapshot','',
        '352 trials from 22 participants (11 female, 11 male); 176 trials per condition; zero exclusions/unmatched trials.', '',
        'All 2,112 ratings were compared directly with the original Word XML cells, including question text/order, condition, object, trial position, raw text, source hashes and the private investigator-confirmed annotation. All 352 original EEG hashes also match. This is computational verification, NOT a human visual check or independent confirmation of physical identity/contact timing.', '',
        'Matched by participant + condition + trial position + object, with EEG source hashes and timestamp-position agreement. Frozen participant IDs are copied from the existing mapping, not reassigned by sorting names.', '',
        '## Use the tables correctly','',
        '- [Predictors: trial ID plus 140 EEG difference values](predictors_private.csv)',
        '- [Targets: trial ID plus six separate 0-5 ratings](targets_private.csv)',
        '- [Metadata: participant grouping, gender, conditions, objects, timing and quality warnings](analysis_metadata_private.csv)',
        '- [Subjective-only table: all 352 trials, independent of EEG quality flags](subjective_private.csv)',
        '- [Source-cell verification evidence](source_verification_private.csv)',
        '- [Frozen private participant/source mapping](participants_frozen_private.csv)',
        '- [Dataset column contract](dataset_schema.json)',
        '- [Counts and input/output checksums](dataset_summary.json)', '',
        'Join on trial_id, not row position. Only the 140 columns explicitly listed in dataset_schema.json are primary EEG predictors. Do not feed participant IDs, object, condition, gender, quality flags, source details or other ratings into the primary model. Participants, not trial rows, define independent train/test groups. No scaling or model fitting has been applied.', '',
        '## Remaining limitations','',
        'All collected formal trials remain included under the user-selected filter-only policy. No quality-based time mask, artifact repair or clean-data certification is implied. Suspected reference-period disturbances may affect difference features; protocol-based timing is used for 16 trials. Quality sensitivity, visual/source review where warranted, report corrections and final analysis-plan approval remain open.', '',
        'This immutable-output snapshot freezes computational inputs/joins only; it is not final scientific approval. No statistics or ML have run. Originals and older outputs are unchanged. Keep these participant-level outputs out of public GitHub.', '']
    (output/'DATASET_REPORT.md').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('snapshot_input_sha256','output_sha256')},indent=2))
    return 0
