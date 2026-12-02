import unittest

from tactisense.preprocessing.eeg_review import assess_trial, usable_intervals


class ReviewTests(unittest.TestCase):
    def trial(self):
        return dict(record_samples=2560, reference_start_sample=0, touch_start_sample=512, touch_end_sample=1792)

    def reviewed(self, artifacts=None):
        return dict(review_status="reviewed_with_artifacts" if artifacts else "reviewed_no_artifacts",
                    reviewer="test reviewer", reviewed_at="2026-11-26T12:00:00+00:00", artifacts=artifacts or [])

    def artifact(self, start, end, channels=None):
        return dict(onset_seconds=start, end_seconds=end, channels=channels or ["P7"], reason="Test disturbance")

    def test_pending_is_not_clean_and_explicit_no_artifacts_can_be_eligible(self):
        self.assertEqual(assess_trial(self.trial(), dict(review_status="pending", artifacts=[]))["status"], "pending_review")
        result = assess_trial(self.trial(), self.reviewed())
        self.assertEqual(result["status"], "eligible_under_initial_rules")
        self.assertEqual(result["reference_usable_seconds"], 4)
        self.assertEqual(result["touch_usable_seconds"], 10)

    def test_overlapping_artifacts_union_and_short_fragments_do_not_join(self):
        self.assertEqual(usable_intervals(0, 1280, [(256, 512), (384, 768)]), [(0, 256), (768, 1280)])
        # 1.5 + 1.5 seconds must not become 3 usable seconds across a rejected gap.
        self.assertEqual(usable_intervals(0, 512, [(192, 320)]), [])

    def test_one_channel_affects_common_time_and_reference_failure_is_reported(self):
        result = assess_trial(self.trial(), self.reviewed([self.artifact(1.5, 2.5)]))
        self.assertEqual(result["reference_usable_seconds"], 0)
        self.assertEqual(result["touch_usable_seconds"], 10)
        self.assertEqual(result["status"], "fails_initial_duration_rules")

    def test_boundary_clipping_exact_thresholds_and_no_double_subtraction(self):
        result = assess_trial(self.trial(), self.reviewed([self.artifact(0, 1), self.artifact(10, 16), self.artifact(11, 12)]))
        self.assertEqual(result["reference_usable_seconds"], 3)
        self.assertEqual(result["touch_usable_seconds"], 6)
        self.assertEqual(result["status"], "eligible_under_initial_rules")

    def test_review_provenance_invalid_channels_and_interval_validation(self):
        invalid = [dict(self.reviewed(), reviewer=""), dict(self.reviewed(), reviewed_at="2026-11-26T12:00:00"),
                   dict(self.reviewed(), review_status="reviewed_with_artifacts")]
        invalid += [self.reviewed([self.artifact(start, end, channels)]) for start, end, channels in
                    [(1, 2, ["CQ_AF3"]), (-1, 2, ["AF3"]), (3, 2, ["AF3"]), (1, float("nan"), ["AF3"])]]
        for review in invalid:
            with self.subTest(review=review), self.assertRaises(ValueError):
                assess_trial(self.trial(), review)


if __name__ == "__main__":
    unittest.main()
