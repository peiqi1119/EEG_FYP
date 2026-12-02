import unittest

from tactisense.ingestion.eeg_timing import marker_intervals, resolve_intervals, select_confirmed_events


class TimingTests(unittest.TestCase):
    def test_confirmed_second_event_ends_touch_not_later_stop(self):
        events = self.events(4.638101, 15.827323) + [dict(type="stop", latency="20.551315")]
        choice = dict(marker_file="sample.csv", marker_sha256="known", touch_event_number=1,
                      stop_event_number=2, reason="Confirmed first touch and first stop")
        selected, reason = select_confirmed_events(events, "sample.csv", "known", [choice])
        self.assertEqual(len(selected), 2)
        self.assertEqual(reason, choice["reason"])
        row = resolve_intervals(selected, 25)
        self.assertEqual(row["touch_end_seconds"], 15.827323)
        self.assertEqual(row["timing_source"], "actual_markers")
        unchanged, reason = select_confirmed_events(events, "another.csv", "known", [choice])
        self.assertEqual(unchanged, events)
        self.assertEqual(reason, "")
        with self.assertRaises(ValueError):
            select_confirmed_events(events, "sample.csv", "changed_hash", [choice])

    def test_confirmed_fallback_for_missing_and_partial_pairs_is_labelled(self):
        for events in ([], [dict(type="touch", latency="5")], [dict(type="stop", latency="15")]):
            with self.subTest(events=events):
                row = resolve_intervals(events, 16)
                self.assertEqual(row["timing_source"], "investigator_confirmed_nominal_fallback")
                self.assertEqual(row["reference_start_sample"], 0)
                self.assertEqual(row["touch_start_sample"], 512)
                self.assertEqual(row["touch_end_sample"], 1792)
                self.assertEqual(row["touch_samples"], 1280)

    def test_complete_pairs_take_precedence_and_bad_complete_events_do_not_fallback(self):
        row = resolve_intervals(self.events(8, 18), 20)
        self.assertEqual(row["timing_source"], "actual_markers")
        self.assertEqual(row["touch_start_sample"], 1024)
        for events, duration in ((self.events(14, 4), 20), ([], 13),
                                 (self.events(4, 14) + [dict(type="touch", latency="5")], 20)):
            with self.subTest(events=events), self.assertRaises(ValueError):
                resolve_intervals(events, duration)

    def events(self, start, stop):
        return [dict(type="touch", latency=str(start)), dict(type="stop", latency=str(stop))]

    def test_delayed_contact_uses_marker_not_nominal_four_seconds(self):
        row = marker_intervals(self.events(8.268952, 19.028741), 26)
        self.assertAlmostEqual(row["reference_start_seconds"], 4.268952)
        self.assertEqual(row["touch_start_sample"], 1059)
        self.assertEqual(row["touch_end_sample"], 2436)
        self.assertEqual(row["reference_samples"], 512)

    def test_early_contact_clips_reference_to_recording_start(self):
        row = marker_intervals(self.events(3.318512, 13.5), 14)
        self.assertEqual(row["reference_start_sample"], 0)
        self.assertEqual(row["touch_start_sample"], 425)
        self.assertEqual(row["touch_end_sample"], 1728)

    def test_missing_ambiguous_out_of_range_and_short_markers_are_not_guessed(self):
        bad = [[], self.events(4, 14)[:1], self.events(4, 14) + [dict(type="touch", latency="5")],
               self.events(14, 4), self.events(4, 20), self.events(1, 11), self.events(4, 8),
               self.events(float("nan"), 14)]
        for events in bad:
            with self.subTest(events=events), self.assertRaises(ValueError):
                marker_intervals(events, 16)


if __name__ == "__main__":
    unittest.main()
