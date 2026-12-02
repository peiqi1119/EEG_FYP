from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.stats import PermutationMethod, wilcoxon

from tactisense.analysis.eeg_rq1 import adjust_family, build_blocks, omnibus, run, signed_rank
from tactisense.ingestion.questionnaires import CONDITIONS, DIMENSIONS


class RQ1Tests(unittest.TestCase):
    def test_friedman_perfect_agreement_and_degenerate_blocks(self):
        values=np.tile([0,0,1,2,3,4,5,5],(22,1))
        result=omnibus(values)
        self.assertAlmostEqual(result['statistic'],154)
        self.assertAlmostEqual(result['kendall_w'],1)
        self.assertTrue(0<result['p_raw']<.001)
        result=omnibus(np.ones((22,8)))
        self.assertEqual(result['status'],'not_estimable')
        self.assertEqual(result['p_raw'],'')
        self.assertEqual(omnibus(np.ones((2,8)))['status'],'not_estimable')
        with self.assertRaises(ValueError):
            omnibus(np.zeros((22,7)))

    def test_exact_tied_zero_ranks_match_independent_brute_force_and_scipy(self):
        a=np.array([3,1,2,2,5,0]); b=np.array([1,2,2,0,2,1])
        # Differences [2,-1,0,2,3,-1]; nonzero absolute average ranks
        # are [3.5,1.5,3.5,5,1.5], so observed positive rank sum=12.
        result=signed_rank(a,b,42)
        ranks=np.array([3.5,1.5,3.5,5,1.5])
        samples=np.array([np.dot(bits,ranks) for bits in product((0,1),repeat=5)])
        expected=min(1,2*min(np.mean(samples<=12),np.mean(samples>=12)))
        self.assertEqual(result['p_raw'],expected)
        self.assertEqual(result['n_zero'],1)
        self.assertEqual(result['permutation_assignments'],32)
        self.assertEqual(result['w_positive'],12)
        self.assertAlmostEqual(result['rank_biserial'],.6)
        difference=(a-b)[a!=b]
        reference=wilcoxon(difference,zero_method='wilcox',alternative='two-sided',
                           method=PermutationMethod(n_resamples=np.inf))
        self.assertEqual(result['statistic'],reference.statistic)
        self.assertEqual(result['p_raw'],reference.pvalue)
        reverse=signed_rank(b,a,42)
        self.assertEqual(reverse['p_raw'],result['p_raw'])
        self.assertAlmostEqual(reverse['rank_biserial'],-result['rank_biserial'])

    def test_all_zero_and_all_positive_effect_direction(self):
        result=signed_rank([2,2,0],[2,2,0],42)
        self.assertEqual(result['p_raw'],1)
        self.assertEqual(result['rank_biserial'],'')
        self.assertEqual(result['n_pairs'],3)
        self.assertEqual(result['n_nonzero'],0)
        result=signed_rank([1]*4,[0]*4,42)
        self.assertEqual(result['p_raw'],2/16)
        self.assertEqual(result['rank_biserial'],1)

    def test_exact_threshold_and_monte_carlo_seed_and_tail_correction(self):
        result=signed_rank([1]*16,[0]*16,42)
        self.assertEqual(result['permutation_mode'],'exact_sign_assignments')
        self.assertEqual(result['permutation_assignments'],65536)
        self.assertEqual(result['p_raw'],2/65536)
        first=signed_rank([1]*17,[0]*17,42,resamples=999,batch=100)
        second=signed_rank([1]*17,[0]*17,42,resamples=999,batch=100)
        self.assertEqual(first,second)
        self.assertEqual(first['permutation_mode'],'monte_carlo_sign_assignments')
        self.assertEqual(first['permutation_assignments'],999)
        self.assertEqual(first['p_raw'],min(1,2*min((first['tail_lower']+1)/1000,(first['tail_upper']+1)/1000)))
        self.assertGreater(first['p_raw'],0)

    def test_bh_full_family_and_nonestimable_not_relabelled(self):
        rows=[dict(p_raw=p) for p in (.01,.04,.03,'')]
        adjust_family(rows,4)
        np.testing.assert_allclose([r['p_bh'] for r in rows[:3]],[.04,.04*4/3,.04*4/3])
        self.assertEqual(rows[3]['p_raw'],'')
        self.assertEqual(rows[3]['p_bh'],'')
        self.assertEqual(rows[3]['adjustment_input'],1)
        self.assertFalse(rows[3]['bh_significant'])
        with self.assertRaises(ValueError):
            adjust_family(rows,12)

    def test_block_join_uses_object_identity_and_rejects_duplicates(self):
        rows=[dict(participant_id=f'P{p:03d}',condition=c,object_code=f'O{o:02d}',
                   **{d:str(o%6) for d in DIMENSIONS}) for p in range(1,23) for c in CONDITIONS for o in range(1,9)]
        people,blocks=build_blocks(rows[::-1])
        self.assertEqual(len(people),22)
        self.assertEqual(len(blocks),12)
        np.testing.assert_array_equal(blocks[('blindfolded','fear')][0],[1,2,3,4,5,0,1,2])
        with self.assertRaises(ValueError):
            build_blocks(rows+[rows[0]])
        with self.assertRaises(ValueError):
            build_blocks(rows[:-1])

    def test_invalid_inputs_and_nonempty_output_fail(self):
        for a,b in (([1],[1,2]),([np.nan],[0]),([6],[0]),([1.5],[0]),([],[])):
            with self.assertRaises(ValueError):
                signed_rank(a,b,42)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); marker=root/'keep.txt'
            marker.write_text('preserved',encoding='utf-8')
            with self.assertRaises(ValueError):
                run(root/'missing.json',root/'missing.docx',root)
            self.assertEqual(marker.read_text(encoding='utf-8'),'preserved')


if __name__=='__main__':
    unittest.main()
