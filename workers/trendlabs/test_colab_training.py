"""Small deterministic tests without downloading models or market data."""
import unittest

from trendlabs.colab_training import frame, risk_examples


class ColabRiskTests(unittest.TestCase):
    def test_synthetic_examples_are_disjoint_and_repeatable(self):
        train, val = risk_examples("train"), risk_examples("validation")
        assert len(train) == 345
        assert len(val) == 92
        assert train == risk_examples("train")
        assert not {r["id"] for r in train} & {r["id"] for r in val}
        assert not {r["messages"][1]["content"] for r in train} & {r["messages"][1]["content"] for r in val}
        assert all(r["source"]["kind"] == "synthetic deterministic reference" for r in train + val)
        with self.assertRaises(ValueError):
            risk_examples("test")


    def test_forecast_frame_causal_times_and_feature_whitelist(self):
        row = {"id": "test", "kind": "daily_trend", "inputs": {
            "observed_through": "2021-01-05", "features": {"r1": 1.2, "future_return": 99.0}},
            "labels": {"label_end": "2021-01-07", "realized_move": "UP", "forward_close_return_pct": 5.0}}
        result = frame([row], "daily_trend")
        assert result.iloc[0]["r1"] == 1.2
        assert "future_return" not in result.columns and "forward_close_return_pct" not in result.columns
        assert result.iloc[0]["label_end"] > result.iloc[0]["observed"]
        row["labels"]["label_end"] = "2021-01-04"
        with self.assertRaises(ValueError):
            frame([row], "daily_trend")
