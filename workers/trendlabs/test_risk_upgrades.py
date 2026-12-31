"""Regression cases for paper-only execution and quantitative research guardrails."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from trendlabs.agents import BaseAgent, Signal
from trendlabs.backtest import BacktestEngine, Book
from trendlabs.db import Store
from trendlabs.features import FEATURE_COLUMNS, build_feature_frame
from trendlabs.simulator import PaperSimulator
from trendlabs.test_backtest import _synth_candles
from trendlabs.trendlab_upgrades import (
    ExecutionEngine, RiskManager, compute_benchmark_analytics,
    deflated_sharpe_ratio, purged_walk_forward_folds, assert_no_data_leakage,
)


class UpgradeTests(unittest.TestCase):
    def test_long_short_gap_stops_and_fee(self):
        engine = ExecutionEngine(5, 5)
        for side, stop, o, h, l, expected, reason in [
            ("LONG", 100, 95, 98, 90, 95*.9995, "STOP_GAP_DOWN"),
            ("LONG", 100, 110, 112, 90, 100*.9995, "STOP_HIT"),
            ("SHORT", 100, 105, 110, 103, 105*1.0005, "STOP_GAP_UP"),
            ("SHORT", 100, 90, 101, 80, 100*1.0005, "STOP_HIT"),
        ]:
            triggered, fill, fee, actual_reason = engine.process_exit(side, stop, o, h, l)
            self.assertTrue(triggered)
            self.assertAlmostEqual(fill, expected)
            self.assertAlmostEqual(fee, expected*.0005)
            self.assertEqual(reason, actual_reason)
        self.assertEqual(engine.process_exit("LONG", 100, 105, 110, 101), (False, 0., 0., "NONE"))
        with self.assertRaises(ValueError):
            engine.process_exit("LONG", 100, 105, 104, 100)

    def test_absolute_exposure_sector_unknown_and_directional_corr(self):
        m = RiskManager(min_correlation_pairs=3, correlation_window=5)
        frame = pd.DataFrame({"A": [.01,.03,-.02,.04,.05],
                              "B": [.01,.03,-.02,.04,.05]})
        sectors = {"A": "Tech", "B": "Energy"}
        self.assertEqual(m.evaluate_order("B", 400, 1000, {"A": -700}, frame, sectors)[1],
                         "REJECT_MAX_GROSS_EXPOSURE")
        self.assertFalse(m.evaluate_order("B", 100, 1000, {"A": -350}, frame, {})[0])
        self.assertFalse(m.evaluate_order("B", 100, 1000, {"A": 100}, frame, sectors)[0])
        self.assertTrue(m.evaluate_order("B", -100, 1000, {"A": 100}, frame, sectors)[0])
        self.assertFalse(m.evaluate_order("B", 100, 1000, {"A": 100}, frame.iloc[:2], sectors)[0])
        self.assertFalse(m.evaluate_order("B", 100, 1000, {"A": 100}, frame, sectors, as_of=1)[0])
        self.assertTrue(m.evaluate_order("A", -100, 1000, {"A": 900}, frame, sectors)[0])

    def test_benchmark_and_dsr(self):
        benchmark = pd.Series([.01, -.02, .03, -.01])
        strat = benchmark*1.5 + .002
        metrics = compute_benchmark_analytics(strat, benchmark)
        self.assertAlmostEqual(metrics["beta"], 1.5)
        self.assertAlmostEqual(metrics["alpha"], .002*252)
        self.assertEqual(metrics["paired_observations"], 4)
        self.assertIsNone(compute_benchmark_analytics(benchmark, benchmark*0)["beta"])
        self.assertIsNone(compute_benchmark_analytics(benchmark, benchmark)["information_ratio"])
        p1 = deflated_sharpe_ratio(1., None, 1, 252, periods_per_year=252)
        p20 = deflated_sharpe_ratio(1., .5, 20, 252, periods_per_year=252)
        self.assertGreater(p1, 0.)
        self.assertGreater(p20, p1)
        self.assertAlmostEqual(p20, deflated_sharpe_ratio(1/math.sqrt(252.), .5/math.sqrt(252.),20,252))
        self.assertIsNone(deflated_sharpe_ratio(1., None, 20, 252))
        self.assertIsNone(deflated_sharpe_ratio(1., .5, 20, 1))

    def test_purge_and_embargo(self):
        folds = list(purged_walk_forward_folds(100, 3, 5, 4))
        for tr, te in folds:
            self.assertLess(max(tr) + 5, min(te))
            self.assertTrue(len(tr) > 0 and len(te) > 0)
        for (_, a), (_, b) in zip(folds, folds[1:]):
            self.assertEqual(b[0]-a[-1]-1, 4)
        ends = [i+5 for i in range(100)]
        ends[18] = 99  # missing observations can extend actual label span
        folds = list(purged_walk_forward_folds(100, 3, 5, 4, min_train_size=15,
                                               label_end_indices=ends))
        self.assertTrue(all(max(ends[i] for i in tr) < min(te) for tr, te in folds))
        self.assertTrue(all(18 not in tr for tr, _ in folds))
        with self.assertRaises(ValueError):
            list(purged_walk_forward_folds(10, 5))

    def test_feature_pipeline_prefix_invariance_and_negative_control(self):
        frame = _synth_candles(250)
        self.assertTrue(assert_no_data_leakage(lambda f: build_feature_frame(f)[FEATURE_COLUMNS], frame))
        with self.assertRaises(AssertionError):
            assert_no_data_leakage(lambda f: f["close"].shift(-1), frame)

    def test_execution_replay_and_gap_fill_not_double_slippage(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp)/"test.db")
            engine = BacktestEngine(store)
            agent = engine.agents[0]
            dates = pd.date_range("2020-01-01", periods=2, tz="UTC")
            book = Book(2000, {"AAPL": {"qty": 10, "avg_entry": 110,
                                        "stop_loss": 100, "opened_at": str(dates[0])}})
            series = {"AAPL": pd.DataFrame({"ts": dates, "open": [110,95],
                                           "high": [112,98], "low": [105,90], "close": [110,95]})}
            mappings = {"AAPL": [0,1]}
            trades = []
            engine._execute_pending(agent, book, [Signal("AAPL","long",100,"still long",1)],
                   series,mappings,1,"1d",trades,pd.DataFrame(index=dates),dates[1])
            self.assertEqual(len(trades),1)
            self.assertEqual(trades[0]["reason"],"STOP_GAP_DOWN")
            self.assertAlmostEqual(trades[0]["price"],95*.9995)
            self.assertAlmostEqual(trades[0]["fee"],95*.9995*.0005*10)
            self.assertFalse(book.positions)

    def test_wait_for_fresh_symbol_bar_and_stop_on_same_bar(self):
        class OneEntry(BaseAgent):
            id, name = "test_entry", "Test entry"
            def evaluate(self, symbol, candles):
                if symbol == "AAPL" and len(candles) == 221:
                    return Signal(symbol, "long", 95., "known close", 1.)
                return Signal(symbol, "flat", None, "flat", 0.)

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp)/"test.db")
            aapl = _synth_candles(230)
            # Complete first signal at index 220, remove next global bar for AAPL.
            aapl[["open", "high", "low", "close"]] = [100., 101., 99., 100.]
            fill_ts = str(aapl.iloc[222].ts)
            aapl.loc[222, ["open", "high", "low", "close"]] = [100., 102., 94., 100.]
            aapl = aapl.drop(index=221)
            spy = _synth_candles(230)
            spy["symbol"] = "SPY"
            store.upsert_candles(aapl)
            store.upsert_candles(spy)
            result = BacktestEngine(store, agents=[OneEntry()]).run(["AAPL", "SPY"], warm_up=220)
            trades = result["agents"][0]["trades"]
            self.assertEqual([t["side"] for t in trades], ["BUY","SELL"])
            self.assertEqual({t["ts"] for t in trades}, {fill_ts})
            self.assertAlmostEqual(trades[1]["price"],95*.9995)
            self.assertEqual(trades[1]["reason"], "STOP_HIT")

    def test_paper_simulator_uses_shared_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp)/"test.db")
            store.upsert_candles(_synth_candles(260))
            sim = PaperSimulator(store)
            result = sim.run(["AAPL"], warm_up=220)
            self.assertEqual(result["execution_model"], "signal_on_bar_close_fill_next_open")
            self.assertEqual(len(result["leaderboard"]),4)
            self.assertEqual(result["trades"], len(store.get_trades(limit=10000)))


if __name__ == "__main__":
    unittest.main()
