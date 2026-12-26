import unittest

import numpy as np
import pandas as pd

from trendlabs.challengers import forecasts, replay


class DailyTests(unittest.TestCase):
    def test_prefix_and_gate(self):
        close = pd.DataFrame({k: np.arange(250.) + 100 for k in ["SPY", "QQQ", "AAPL"]})
        close.loc[220:, "SPY"] = 100
        def compute(c):
            return forecasts(c, c+1, c-1)
        full = compute(close)
        for actual, prefix in zip(full, compute(close.iloc[:215])):
            pd.testing.assert_frame_equal(actual.iloc[:215], prefix)
        self.assertGreater(full[1].AAPL.iloc[210], 0)
        self.assertEqual(full[1].iloc[220].sum(), 0)

    def test_gap_and_delay(self):
        price = np.full((202, 1), 100.)
        price[-1] = 80
        weights = np.ones_like(price)
        args = dict(stops=weights*90, dates_week=np.zeros(len(price)))
        self.assertEqual(replay([price]*4, weights, 0, **args)["drawdown_pct"], -20)
        self.assertEqual(replay([price]*4, weights, 0, delay=1, **args)["drawdown_pct"], 0)
