from pathlib import Path
import tempfile
import unittest

import numpy as np

from tactisense.analysis.eeg_descriptives import describe, groups, keyed, make_tables, participant_means, run


class DescriptiveTests(unittest.TestCase):
    def test_hand_calculated_quantiles_and_sample_sd(self):
        result=describe([0,1,2,3])
        self.assertEqual(result['median'],1.5)
        self.assertEqual(result['q1'],.75)
        self.assertEqual(result['q3'],2.25)
        self.assertEqual(result['iqr'],1.5)
        self.assertEqual(result['mean'],1.5)
        self.assertAlmostEqual(result['sample_sd'],np.sqrt(5/3))
        self.assertEqual(describe([2])['sample_sd'],'')
        for values in ([],[1,np.nan],[np.inf],[[1,2]]):
            with self.assertRaises(ValueError):
                describe(values)

    def test_participants_not_trials_receive_equal_weight(self):
        means=participant_means([0,0,10],['a','a','b'])
        np.testing.assert_array_equal(means,[0,10])
        self.assertEqual(describe(means)['mean'],5)
        self.assertNotEqual(describe(means)['mean'],np.mean([0,0,10]))
        matrix=participant_means([[0,2],[0,4],[10,8]],['a','a','b'])
        np.testing.assert_array_equal(matrix,[[0,3],[10,8]])
        for values,people in (([],[]),([1],[]),([np.nan],['a'])):
            with self.assertRaises(ValueError):
                participant_means(values,people)

    def fixtures(self):
        metadata=[]; ratings=[]; eeg=[]
        for person,gender,value in (('P001','female',1),('P002','male',3)):
            for condition in ('blindfolded','eyes_open'):
                for obj in range(1,9):
                    metadata.append(dict(trial_id=f'{person}_{condition}_{obj}',participant_id=person,
                        condition=condition,gender=gender,object_code=f'O{obj:02d}',
                        amplitude_flag_in_any_scenario='True' if person=='P001' else 'False',
                        timing_source='actual_markers',reference_start_sample='0',touch_start_sample='512',touch_end_sample='1792'))
                    ratings.append([value]*6)
                    eeg.append([value]*420)
        return metadata,np.array(ratings),np.array(eeg)

    def test_tables_counts_groups_units_and_warning_only(self):
        metadata,ratings,eeg=self.fixtures()
        r,e,d,q=make_tables(metadata,ratings,eeg)
        self.assertEqual(len(list(groups(metadata))),54)
        self.assertEqual((len(r),len(e),len(d),len(q)),(324,22680,1944,54))
        cell=next(row for row in r if row['condition']=='blindfolded' and row['object_code']=='all_objects'
                  and row['gender']=='all' and row['dimension']=='fear')
        self.assertEqual((cell['n_trials'],cell['n_participants'],cell['n']),(16,2,2))
        self.assertEqual(cell['median'],2)
        counts=[row for row in d if row['condition']=='blindfolded' and row['object_code']=='all_objects'
                and row['gender']=='all' and row['dimension']=='fear']
        self.assertEqual(sum(row['count'] for row in counts),16)
        self.assertAlmostEqual(sum(row['percentage'] for row in counts),100)
        quality=next(row for row in q if row['condition']=='blindfolded' and row['object_code']=='all_objects'
                     and row['gender']=='all')
        self.assertEqual(quality['trials_with_amplitude_warning'],8)
        self.assertEqual(quality['excluded_trials'],0)
        self.assertFalse(quality['artifact_free_certification'])
        self.assertEqual(quality['reference_seconds_median'],4)
        self.assertEqual(quality['touch_seconds_median'],10)
        first=e[:420]
        self.assertEqual((first[0]['period'],first[0]['channel'],first[0]['band'],first[0]['power']),
                         ('reference','AF3','delta','absolute'))
        self.assertEqual(first[-1]['units'],'fraction-point difference')
        self.assertEqual((first[-1]['period'],first[-1]['channel'],first[-1]['band'],first[-1]['power']),
                         ('delta','AF4','gamma','relative'))

    def test_duplicate_keys_and_missing_expected_group_fail(self):
        with self.assertRaises(ValueError):
            keyed([dict(trial_id='x'),dict(trial_id='x')])
        metadata,_,_=self.fixtures()
        with self.assertRaises(ValueError):
            list(groups([r for r in metadata if r['gender']=='female']))

    def test_nonempty_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            marker=root/'keep.txt'
            marker.write_text('unchanged',encoding='utf-8')
            with self.assertRaises(ValueError):
                run(root/'missing.json',root)
            self.assertEqual(marker.read_text(encoding='utf-8'),'unchanged')


if __name__=='__main__':
    unittest.main()
