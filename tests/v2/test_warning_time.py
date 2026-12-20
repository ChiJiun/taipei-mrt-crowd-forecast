"""Events start at the left edge of an hourly bin, after observing the preceding bin."""
import importlib
import unittest

import pandas as pd


class WarningTimeTest(unittest.TestCase):
    def test_only_second_horizon_for_first_hour_has_positive_lead(self):
        replay = importlib.import_module("43_alert_backtest")
        df = pd.DataFrame({
            "station": ["A"] * 6,
            "ts_target": pd.date_range("2026-09-01 06:00", periods=6, freq="h"),
            "label": [1, 1, 0, 1, 0, 1],
            "routine": [0, 0, 0, 1, 0, 0],
            "p1": [1, 0, 0, 1, 0, 0],
            "p2": [0, 1, 1, 0, 0, 1],
        })
        metrics, events = replay.evaluate(df, .5, return_events=True, completed_hour=True)
        self.assertEqual(events.lead_h.tolist(), [0, 0, 1])
        self.assertEqual(metrics["missed_events"], 2)
        self.assertEqual(metrics["prewarn_nonroutine"], .5)
        self.assertEqual(metrics["false_alarm_hours"], 1)
        self.assertEqual(metrics["mean_lead_h"], 1)
        legacy = replay.evaluate(df, .5)
        self.assertEqual(metrics["prewarn_rate"], legacy["share_lead2"])
        self.assertEqual(metrics["hour_recall"], legacy["hour_recall"])
