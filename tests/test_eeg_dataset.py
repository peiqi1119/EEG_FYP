from copy import deepcopy
import tempfile
from pathlib import Path
import unittest

from tactisense.preprocessing.eeg_all_data import sha
from tactisense.features.eeg_dataset import indexed, join_rows, run, verify_document
from tactisense.features.eeg_features import FEATURES
from tactisense.ingestion.questionnaires import DIMENSIONS, extract_document
import test_questionnaires as questionnaire_fixtures


def string_rows(rows):
    return [{k:str(v) for k,v in r.items()} for r in rows]


class DatasetTests(unittest.TestCase):
    def test_document_cells_and_context_checked_independently(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'synthetic.docx'
            questionnaire_fixtures.QuestionnaireTests().document(path)
            ratings,audit,issues=extract_document(path,'P001','Female Subject/synthetic.docx')
            self.assertFalse(issues)
            person=dict(participant_id='P001',source_document='Female Subject/synthetic.docx',source_sha256=sha(path))
            checked=verify_document(path,person,string_rows(ratings),string_rows(audit),{})
            self.assertEqual(len(checked),96)
            self.assertTrue(all(r['verification']=='source_xml_exact_match' for r in checked))
            self.assertTrue(all(r['manually_verified'] is False for r in checked))
            for field,value in (('object_code','O01'),('fear','5'),('condition','eyes_open'),('trial_position',2)):
                changed=deepcopy(ratings); changed[0][field]=value
                with self.assertRaises(ValueError):
                    verify_document(path,person,string_rows(changed),string_rows(audit),{})
            changed=deepcopy(audit); changed[0]['raw_rating']='5'
            with self.assertRaises(ValueError):
                verify_document(path,person,string_rows(ratings),string_rows(changed),{})
            with self.assertRaises(ValueError):
                verify_document(path,dict(person,source_sha256='changed'),string_rows(ratings),string_rows(audit),{})

    def fixtures(self):
        people=[dict(participant_id='P001',source_document='Female Subject/synthetic.docx',source_sha256='word_hash')]
        ratings=[]; matches=[]; features=[]; metadata=[]
        for n in (1,2):
            identifier=f'P001_eyes_open_T{n:02d}_O{n:02d}'
            row=dict(participant_id='P001',condition='eyes_open',trial_position=str(n),object_code=f'O{n:02d}',
                source_document=people[0]['source_document'],source_sha256='word_hash',source_table=str(n),
                validation_status='parsed_not_manually_verified',**{d:str(n) for d in DIMENSIONS})
            ratings.append(row)
            matches.append(dict(row,eeg_source_file=f'synthetic_{n}.edf',eeg_sha256=f'eeg_hash_{n}',
                timestamp_position=str(n),match_status='filename_variant_review'))
            features.append(dict(trial_id=identifier,**{f'{p}_{k}':str(v) for k in FEATURES
                for p,v in (('reference',1),('touch',n+1),('delta',n))}))
            metadata.append(dict(trial_id=identifier,participant_id='P001',condition='eyes_open',
                trial_position=str(n),object_code=f'O{n:02d}',source_sha256=f'eeg_hash_{n}',
                included_for_all_data_analysis='True',amplitude_flag_in_any_scenario='True',
                prior_automated_classification='insufficient_under_automated_rules'))
        return ratings,matches,features,metadata,people

    def test_join_is_keyed_keeps_flagged_and_separates_predictors(self):
        ratings,matches,features,metadata,people=self.fixtures()
        predictors,targets,context=join_rows(ratings[::-1],matches[::-1],features,metadata[::-1],people)
        self.assertEqual(len(predictors),2)
        self.assertEqual(len(predictors[0]),141)
        self.assertEqual(targets[0]['fear'],1)
        self.assertEqual(targets[1]['fear'],2)
        self.assertEqual(predictors[0]['delta_AF3_alpha_absolute'],1)
        self.assertEqual(context[0]['amplitude_flag_in_any_scenario'],'True')
        self.assertEqual(context[0]['gender'],'female')
        self.assertNotIn('fear',predictors[0])
        self.assertNotIn('gender',predictors[0])

    def test_duplicate_missing_identity_and_source_mismatches_fail(self):
        with self.assertRaises(ValueError):
            indexed([dict(key='x'),dict(key='x')],['key'])
        for index in range(4):
            data=list(self.fixtures()); data[index]=data[index][:-1]
            with self.assertRaises(ValueError):
                join_rows(*data)
        for field,value in (('object_code','O08'),('source_sha256','other_hash'),('trial_position','8')):
            data=self.fixtures(); data[3][0][field]=value
            with self.assertRaises(ValueError):
                join_rows(*data)
        data=self.fixtures(); data[1][0]['timestamp_position']='8'
        with self.assertRaises(ValueError):
            join_rows(*data)

    def test_bad_values_and_extra_predictors_fail(self):
        for value in ('','nan','6','2.5'):
            data=self.fixtures(); data[0][0]['fear']=value; data[1][0]['fear']=value
            with self.assertRaises(ValueError):
                join_rows(*data)
        for key,value in (('delta_AF3_alpha_absolute','nan'),('delta_AF3_alpha_absolute','9'),('fear','2')):
            data=self.fixtures(); data[2][0][key]=value
            with self.assertRaises(ValueError):
                join_rows(*data)

    def test_nonempty_output_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            marker=root/'keep.txt'
            marker.write_text('preserve',encoding='utf-8')
            with self.assertRaises(ValueError):
                run(root/'absent.json',root,root,root,root,root/'absent.json',root)
            self.assertEqual(marker.read_text(encoding='utf-8'),'preserve')


if __name__=='__main__':
    unittest.main()
