from itertools import combinations
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import PermutationMethod, mannwhitneyu

from tactisense.analysis.eeg_condition_gender import analyse, gender_cohort, mann_whitney_labels, run
from tactisense.ingestion.questionnaires import CONDITIONS, DIMENSIONS


class ConditionGenderTests(unittest.TestCase):
    def test_tied_exact_permutation_matches_pair_count_brute_force_and_scipy(self):
        female=np.array([1,1,5]); male=np.array([0,2,3])
        result=mann_whitney_labels(female,male,42)
        def pair_u(a,b):
            return sum(float(x>y)+.5*float(x==y) for x in a for y in b)
        observed=pair_u(female,male)
        pooled=np.r_[female,male]
        distribution=[]
        for chosen in combinations(range(6),3):
            other=[i for i in range(6) if i not in chosen]
            distribution.append(pair_u(pooled[list(chosen)],pooled[other]))
        distribution=np.array(distribution)
        p=min(1,2*min(np.mean(distribution<=observed),np.mean(distribution>=observed)))
        self.assertEqual(result['u_female'],observed)
        self.assertEqual(result['p_raw'],p)
        self.assertEqual(result['possible_label_assignments'],20)
        self.assertEqual(result['permutation_assignments'],20)
        reference=mannwhitneyu(female,male,alternative='two-sided',method=PermutationMethod(n_resamples=np.inf))
        self.assertEqual(result['p_raw'],reference.pvalue)
        self.assertEqual(result['u_female'],reference.statistic)
        self.assertAlmostEqual(result['rank_biserial'],2*observed/9-1)
        reverse=mann_whitney_labels(male,female,42)
        self.assertEqual(reverse['p_raw'],result['p_raw'])
        self.assertAlmostEqual(reverse['rank_biserial'],-result['rank_biserial'])

    def test_constant_data_and_effect_extremes_are_not_missing(self):
        result=mann_whitney_labels([2,2],[2,2],42)
        self.assertEqual(result['p_raw'],1)
        self.assertEqual(result['rank_biserial'],0)
        self.assertTrue(result['pooled_constant'])
        self.assertEqual(result['u_female'],2)
        result=mann_whitney_labels([5,5],[0,0],42)
        self.assertEqual(result['p_raw'],2/6)
        self.assertEqual(result['rank_biserial'],1)
        self.assertEqual(result['u_female'],4)

    def test_monte_carlo_seed_group_sizes_and_plus_one_tails(self):
        female=[1,2,3,4,5]; male=[0,0,1,1,2]
        first=mann_whitney_labels(female,male,42,max_assignments=1,resamples=1999,batch=100)
        second=mann_whitney_labels(female,male,42,max_assignments=1,resamples=1999,batch=100)
        self.assertEqual(first,second)
        self.assertEqual(first['permutation_mode'],'monte_carlo_label_assignments')
        self.assertEqual(first['permutation_assignments'],1999)
        self.assertEqual(first['possible_label_assignments'],252)
        self.assertEqual((first['n_female'],first['n_male']),(5,5))
        self.assertEqual(first['p_raw'],min(1,2*min((first['tail_lower']+1)/2000,(first['tail_upper']+1)/2000)))
        self.assertGreater(first['p_raw'],0)

    def fixtures(self):
        return [dict(participant_id=f'P{p:03d}',condition=c,object_code=f'O{o:02d}',
                     trial_position=str(o if c=='blindfolded' else 9-o),
                     gender='female' if p<=11 else 'male',**{d:str(o%6) for d in DIMENSIONS})
                for p in range(1,23) for c in CONDITIONS for o in range(1,9)]

    def test_object_pairing_not_position_and_bh_families(self):
        with patch('tactisense.analysis.eeg_condition_gender.mann_whitney_labels',return_value=dict(p_raw=1.)) as fake:
            condition,gender=analyse(self.fixtures()[::-1])
        self.assertEqual((len(condition),len(gender),fake.call_count),(48,96,96))
        self.assertTrue(all(r['p_raw']==1 and r['n_zero']==22 and r['family_size']==48 for r in condition))
        self.assertTrue(all(r['p_bh']==1 and r['family_size']==96 for r in gender))
        self.assertTrue(all(len(args[0][0])==11 and len(args[0][1])==11 for args in fake.call_args_list))

    def test_gender_labels_consistent_per_person_and_expected_counts(self):
        rows=self.fixtures(); people=[f'P{p:03d}' for p in range(1,23)]
        self.assertEqual(int(gender_cohort(rows,people).sum()),11)
        rows[0]['gender']='male'
        with self.assertRaises(ValueError):
            gender_cohort(rows,people)
        with self.assertRaises(ValueError):
            gender_cohort(self.fixtures(),people[:-1])

    def test_invalid_ratings_and_nonempty_output_fail(self):
        for female,male in (([],[0]),([np.nan],[0]),([6],[0]),([1.5],[0])):
            with self.assertRaises(ValueError):
                mann_whitney_labels(female,male,42)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); marker=root/'keep.txt'
            marker.write_text('keep',encoding='utf-8')
            with self.assertRaises(ValueError):
                run(root/'missing.json',root/'missing.docx',root)
            self.assertEqual(marker.read_text(encoding='utf-8'),'keep')


if __name__=='__main__':
    unittest.main()
