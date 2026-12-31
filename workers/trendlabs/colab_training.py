"""Offline risk-aware preparation for TrendLabs Colab experiments.

Forecast validation is classification, not a portfolio backtest. The test
files are never read by this entry point. Inputs are never uploaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss
from trendlabs.trendlab_upgrades import (
    ExecutionEngine, RiskManager, compute_benchmark_analytics,
    deflated_sharpe_ratio, purged_walk_forward_folds, assert_no_data_leakage,
)

NUMERIC = (
    "r1", "r5", "r20", "vol20", "volume_ratio", "ma20_gap", "ma60_gap",
    "drawdown20", "adx14", "atr14_pct", "rsi14", "macd_pct", "macd_hist_pct",
    "ma50_gap", "ma200_gap", "ma50_slope_10", "ma50_vs_ma200_pct",
    "prior_donchian_high_gap_pct", "prior_donchian_low_gap_pct",
    "higher_timeframe_ret_pct", "higher_timeframe_ma_gap_pct",
    "eps_surprise_pct_sign_safe", "reaction_day_return_pct", "rsi_14",
    "volume_vs_sma", "strength", "volatility",
)
CLASSES = ["DOWN", "FLAT", "UP"]
KINDS = ("daily_trend", "earnings_reaction", "trendlabs_hourly_trend", "observed_trend_event")


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open() as fp:
        return [json.loads(line) for line in fp if line.strip()]


def frame(rows, kind):
    records = []
    for row in rows:
        if row["kind"] != kind:
            continue
        i = row["inputs"]
        f = {**i["features"], **{k: i[k] for k in ("strength", "volatility") if k in i}}
        records.append({
            **{k: f.get(k) for k in NUMERIC},
            "id": row["id"], "observed": pd.to_datetime(i.get("observed_through", i.get("detected_at")), utc=True),
            "label_end": pd.to_datetime(row["labels"]["label_end"], utc=True),
            "target": row["labels"]["realized_move"],
        })
    df = pd.DataFrame(records).sort_values(["observed", "id"]).reset_index(drop=True)
    if df["id"].duplicated().any() or not (df["label_end"] > df["observed"]).all():
        raise ValueError(f"{kind}: invalid ID or forward label")
    if not set(df["target"]).issubset(CLASSES):
        raise ValueError(f"{kind}: unexpected target")
    return df


def score(model, train, val, cols):
    model.fit(train[cols], train["target"])
    p = pd.DataFrame(model.predict_proba(val[cols]), columns=model.classes_)
    p = p.reindex(columns=CLASSES, fill_value=0).to_numpy()
    y = val["target"]
    pred = np.array(CLASSES)[p.argmax(axis=1)]
    onehot = np.equal.outer(y.to_numpy(), np.array(CLASSES)).astype(float)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y, p, labels=CLASSES)),
        "multiclass_brier": float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
        "n": len(y),
    }


def research_baselines(data_dir: Path):
    tr = read_rows(data_dir / "forecast_train.jsonl")
    va = read_rows(data_dir / "forecast_validation.jsonl")
    if any(x["split"] != "train" for x in tr) or any(x["split"] != "validation" for x in va):
        raise ValueError("Unexpected split")
    if {r["id"] for r in tr} & {r["id"] for r in va}:
        raise ValueError("Duplicate rows across partitions")
    output = {}
    for kind in KINDS:
        a, b = frame(tr, kind), frame(va, kind)
        if a["label_end"].max() >= b["observed"].min():
            raise ValueError(f"{kind}: training outcomes overlap validation")
        cols = [k for k in NUMERIC if a[k].notna().any()]
        if not cols:
            raise ValueError(f"{kind}: no features")
        # Group all securities with the same observed timestamp before splitting.
        # Purge the exact label interval as well, because rows are sampled sparsely.
        dates = pd.Index(a["observed"].unique()).sort_values()
        cv = []
        for fit, hold in purged_walk_forward_folds(len(dates), n_splits=3,
                                                   purge_bars=0, embargo_bars=5):
            if not len(fit) or not len(hold):
                continue
            start = dates[hold[0]]
            aa = a[a["observed"].isin(dates[fit]) & (a["label_end"] < start)]
            bb = a[a["observed"].isin(dates[hold])]
            if len(aa) < 30 or aa["target"].nunique() < 2:
                continue
            if aa["label_end"].max() >= bb["observed"].min():
                raise AssertionError("Label leakage")
            cv.append({"fit_rows": len(aa), "validation_rows": len(bb),
                       "fit_last_label": str(aa["label_end"].max()), "validation_first": str(start),
                       "prior": score(DummyClassifier(strategy="prior"), aa, bb, cols),
                       "hist_gradient": score(HistGradientBoostingClassifier(
                           max_iter=80, max_leaf_nodes=15, random_state=17), aa, bb, cols)})
        output[kind] = {"train": len(a), "validation": len(b), "features": cols,
                        "forward_cv": cv,
                        "prior": score(DummyClassifier(strategy="prior"), a, b, cols),
                        "hist_gradient": score(HistGradientBoostingClassifier(
                            max_iter=80, max_leaf_nodes=15, random_state=17), a, b, cols)}
    return output


SYSTEM = ("You are TrendLabs' paper-only quantitative research assistant. "
          "Compute deterministic risk checks from the given facts; do not make real trades. "
          "State missing evidence and never invent fills or guaranteed performance.")


def example(id_, task, prompt, answer, split):
    return {"id": id_, "kind": task, "split": split,
            "source": {"kind": "synthetic deterministic reference", "production_module": "trendlab_upgrades.py"},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt},
                         {"role": "assistant", "content": json.dumps(answer, sort_keys=True, allow_nan=False)}]}


def risk_examples(split: str):
    """Use actual module outputs as synthetic supervision, not real market labels."""
    if split not in {"train", "validation"}:
        raise ValueError("Only train and validation are generated")
    rng = np.random.default_rng(42 if split == "train" else 9001)
    n = 180 if split == "train" else 48
    output = []
    for i in range(n):
        side = "LONG" if i % 2 == 0 else "SHORT"
        stop = float(rng.integers(30, 250)) + (0.25 if split == "train" else 0.75)
        delta = float(rng.integers(1, 12))
        scenario = (i // 2) % 3
        sign = 1 if side == "LONG" else -1
        opened = stop + sign * (delta if scenario else -delta)
        if scenario == 2:
            high, low = (opened + delta, stop + delta / 2) if sign == 1 else (stop - delta / 2, opened - delta)
        else:
            high, low = max(opened, stop + delta), min(opened, stop - delta)
        slip, fee = int(rng.integers(1, 16)), int(rng.integers(1, 13))
        triggered, fill, cost, reason = ExecutionEngine(slip, fee).process_exit(side, stop, opened, high, low)
        params = dict(side=side, stop=stop, bar_open=opened, bar_high=high, bar_low=low,
                      slippage_bps=slip, fee_bps=fee)
        answer = dict(triggered=triggered, fill=round(float(fill), 6), fee_per_unit=round(float(cost), 6),
                      reason=reason)
        output.append(example(f"risk-{split}-stop-{i}", "synthetic_stop_execution",
                              "Determine the paper stop fill using adverse slippage and fee per unit. "
                              + json.dumps(params), answer, split))
    # Gross exposure / sector examples keep data coverage identical across splits.
    dates = pd.date_range("2020-01-01", periods=30, tz="UTC")
    for i in range(n // 3):
        equity = 100_000.0
        signed = float(rng.integers(10, 70) * 1000)
        if i % 2: signed = -signed
        notional = float(rng.integers(5, 65) * 1000)
        sectors = {"A": "industrial", "B": "industrial" if i % 3 else "technology"}
        ret = pd.DataFrame({"A": rng.normal(0, .01, 30), "B": rng.normal(0, .01, 30)}, index=dates)
        prompt = {"equity": equity, "existing_signed_notional": {"A": signed}, "candidate": {"B": notional},
                  "sectors": sectors, "returns": ret.round(8).to_dict(orient="list"),
                  "limits": {"gross": 1.0, "sector": .4, "pairwise_corr": .75,
                             "min_correlation_pairs": 20, "correlation_window": 60},
                  "correlation_definition": "Pearson correlation multiplied by the signs of both positions",
                  "all_returns_available_before_decision": True}
        # Recompute from the rounded evidence actually supplied in prompt.
        rounded = ret.round(8)
        approved, reason = RiskManager().evaluate_order("B", notional, equity, {"A": signed},
                                                      rounded, sectors, as_of=dates[-1])
        output.append(example(f"risk-{split}-order-{i}", "synthetic_risk_gate",
                              "Evaluate the order using the specified exposure/correlation limits. "
                              + json.dumps(prompt), {"approved": approved, "reason": reason}, split))
    for i in range(n // 4):
        bench = rng.normal(.0003, .01, 12).round(7)
        strategy = (0.8 * bench + rng.normal(0, .003, 12)).round(7)
        metrics = compute_benchmark_analytics(pd.Series(strategy), pd.Series(bench), periods_per_year=252)
        answer = {k: round(v, 7) if isinstance(v, float) else v for k, v in metrics.items()}
        output.append(example(f"risk-{split}-benchmark-{i}", "synthetic_benchmark",
                              "Compute paired daily-return CAPM alpha, beta, arithmetic annualized excess, "
                              "tracking error and information ratio. Annual risk-free rate is zero; 252 periods/year. "
                              + json.dumps({"strategy_decimal_returns": strategy.tolist(),
                                            "benchmark_decimal_returns": bench.tolist()}), answer, split))
        sr = round(float(rng.uniform(-.5, 2.5)), 3)
        sd = round(float(rng.uniform(.1, .7)), 3)
        trials = int(rng.integers(1, 80))
        samples = int(rng.integers(80, 650))
        p_value = deflated_sharpe_ratio(sr, sd, trials, samples, periods_per_year=252)
        output.append(example(f"risk-{split}-dsr-{i}", "synthetic_multiple_testing",
                              "Under iid Gaussian period returns, compute one-sided deflated Sharpe p-value. "
                              "Annualized Sharpe and across-trial Sharpe SD use 252 periods/year. "
                              "Do not interpret the result as proof of tradable profitability. "
                              + json.dumps(dict(estimated_sharpe=sr, sharpe_std=sd,
                                                num_experiments=trials, num_samples=samples)),
                              {"p_value": round(p_value, 7) if p_value is not None else None,
                               "interpretation": "research statistic only"}, split))
    for i in range(n // 12):
        size = int(rng.integers(90, 150))
        purge = int(rng.integers(3, 8))
        embargo = int(rng.integers(1, 5))
        folds = list(purged_walk_forward_folds(size, n_splits=3, purge_bars=purge, embargo_bars=embargo))
        fold_bounds = [{"train_start": a[0], "train_end": a[-1], "validation_start": b[0],
                        "validation_end": b[-1]} for a, b in folds]
        output.append(example(f"risk-{split}-fold-{i}", "synthetic_walk_forward",
                              "Compute inclusive zero-based expanding walk-forward fold bounds; "
                              "training must be strictly before validation, with purge and embargo. "
                              "Default initial training size is n_samples // 4; divide remaining "
                              "observations over three folds, extra rows assigned to earliest folds. "
                              + json.dumps(dict(n_samples=size, n_splits=3, purge_bars=purge,
                                                embargo_bars=embargo)), {"folds": fold_bounds}, split))
    return output


def prepare(data_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    # Prefix test proves the harness rejects deliberately future-looking features.
    bar = pd.DataFrame({"Close": np.arange(1., 51.), "Volume": np.arange(51., 101.)})
    assert assert_no_data_leakage(lambda f: f["Close"].rolling(5).mean(), bar)
    try:
        assert_no_data_leakage(lambda f: f["Close"].shift(-1), bar)
    except AssertionError:
        pass
    else:
        raise AssertionError("Leakage harness failed its negative control")
    report = research_baselines(data_dir)
    (out_dir / "forecast_validation_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    seen = set()
    for split in ("train", "validation"):
        rows = read_rows(data_dir / f"instruction_{split}.jsonl") + risk_examples(split)
        for row in rows:
            if row["split"] != split or row["id"] in seen:
                raise ValueError("Instruction split leak")
            seen.add(row["id"])
        with (out_dir / f"risk_instruction_{split}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.data, args.out), indent=2))
