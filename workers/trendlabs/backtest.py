"""Deterministic historical backtester — separate from forward paper-trading state.

Execution model (no look-ahead):
1. Indicators/signals use candles through bar i (completed bar).
2. Orders fill at bar i+1 open (+/- slippage), never the signal bar close.
3. Stop-losses checked against bar i+1 low/high before other exits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from trendlabs.agents import BaseAgent, Signal, build_agents_from_configs
from trendlabs.config import DEFAULT_TIMEFRAME, ROOT, SYMBOLS, INSTRUMENTS
from trendlabs.db import Store
from trendlabs.indicators import enrich
from trendlabs.metrics import compute_metrics
from trendlabs.trendlab_upgrades import ExecutionEngine, RiskManager, deflated_sharpe_ratio
from trendlabs.regimes import (
    attribute_trades_by_regime,
    regime_distribution,
    score_regime_fit,
)
from trendlabs.strategy_config import RiskConfig, StrategyConfig, default_strategy_configs


BACKTEST_DIR = Path(ROOT) / "data" / "backtests"


@dataclass
class Book:
    cash: float
    positions: dict[str, dict] = field(default_factory=dict)


def _git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:  # noqa: BLE001
        return None


def _buy_and_hold_curve(
    prices: pd.Series,
    timestamps: pd.Series,
    starting_cash: float,
) -> list[dict[str, Any]]:
    if prices.empty or float(prices.iloc[0]) <= 0:
        return []
    qty = starting_cash / float(prices.iloc[0])
    return [
        {
            "ts": str(timestamps.iloc[i]),
            "equity": float(qty * float(prices.iloc[i])),
            "cash": 0.0,
        }
        for i in range(len(prices))
    ]


class BacktestEngine:
    """Multi-symbol, multi-agent historical replay with next-open fills."""

    def __init__(
        self,
        store: Store,
        *,
        risk: RiskConfig | None = None,
        agents: list[BaseAgent] | None = None,
        configs: list[StrategyConfig] | None = None,
    ) -> None:
        self.store = store
        self.risk = risk or RiskConfig()
        self.configs_list = configs or default_strategy_configs()
        self.configs = {c.strategy_id: c for c in self.configs_list}
        self.agents = agents or build_agents_from_configs(self.configs_list)
        self.execution = ExecutionEngine(self.risk.slippage_bps, self.risk.fee_bps)
        self.risk_manager = RiskManager(self.risk.max_gross_exposure, self.risk.max_sector_exposure,
                                        self.risk.max_pairwise_corr,
                                        min_correlation_pairs=self.risk.min_correlation_pairs,
                                        correlation_window=self.risk.correlation_window)
        self.sectors = {item["symbol"]: item["sector"] for item in INSTRUMENTS}

    def run(
        self,
        symbols: list[str],
        timeframe: str = "1h",
        warm_up: int = 220,
        benchmark_symbol: str = "SPY",
        test_start_ts: str | None = None,
        test_end_ts: str | None = None,
    ) -> dict[str, Any]:
        risk = self.risk
        series: dict[str, pd.DataFrame] = {}
        for symbol in symbols:
            df = self.store.load_candles(symbol, timeframe)
            if len(df) < warm_up + 5:
                continue
            series[symbol] = enrich(df).reset_index(drop=True)
        if not series:
            raise RuntimeError("No symbols have enough candle history to backtest")

        master_symbol = max(series, key=lambda s: len(series[s]))
        # Union clock ensures a real symbol bar never disappears merely because
        # the longest symbol was missing at that timestamp.
        master = pd.DataFrame({"ts": sorted({ts for df in series.values() for ts in df["ts"]})})
        n = len(master)
        start = min(max(warm_up, 50), n - 2)
        end = n - 1
        if test_start_ts is not None:
            ts_list = master["ts"].astype(str)
            matches = [i for i, t in enumerate(ts_list) if t >= test_start_ts]
            if not matches:
                raise RuntimeError("Test start outside available history")
            start = max(start, matches[0])
        if test_end_ts is not None:
            ts_list = master["ts"].astype(str)
            matches = [i for i, t in enumerate(ts_list) if t <= test_end_ts]
            if not matches:
                raise RuntimeError("Test end outside available history")
            end = min(end, matches[-1])
        if end <= start + 1:
            raise RuntimeError(
                f"Test window too short after warm-up (start={start}, end={end}, n={n})"
            )

        symbol_ts = {sym: df["ts"].astype(str).tolist() for sym, df in series.items()}
        symbol_index_at: dict[str, list[int | None]] = {sym: [None] * n for sym in series}
        for sym, ts_list in symbol_ts.items():
            j = 0
            for i, ts in enumerate(master["ts"].astype(str).tolist()):
                while j + 1 < len(ts_list) and ts_list[j + 1] <= ts:
                    j += 1
                if ts_list[j] <= ts:
                    symbol_index_at[sym][i] = j

        books = {a.id: Book(cash=risk.starting_cash) for a in self.agents}
        trades: dict[str, list[dict[str, Any]]] = {a.id: [] for a in self.agents}
        equity: dict[str, list[dict[str, Any]]] = {a.id: [] for a in self.agents}
        pending: dict[str, list[Signal]] = {a.id: [] for a in self.agents}

        # No forward-fill: correlation uses only genuinely synchronized completed returns.
        prices = pd.concat({sym: df.set_index("ts")["close"] for sym, df in series.items()}, axis=1).sort_index()
        historical_returns = prices.pct_change(fill_method=None)
        for i in range(start, end):
            # Fill pending signals from previous bar at this bar's open
            for agent in self.agents:
                book = books[agent.id]
                fills = pending[agent.id]
                active = [s for s in fills if symbol_index_at[s.symbol][i] is not None
                          and pd.Timestamp(series[s.symbol].iloc[symbol_index_at[s.symbol][i]]["ts"]) == master["ts"].iloc[i]]
                pending[agent.id] = [s for s in fills if s not in active]
                self._execute_pending(
                        agent,
                        book,
                        active,
                        series,
                        symbol_index_at,
                        i,
                        timeframe,
                        trades[agent.id], historical_returns, master["ts"].iloc[i],
                    )

            # Mark equity at this bar close
            marks = self._marks(series, symbol_index_at, i)
            ts = str(master["ts"].iloc[i])
            for agent in self.agents:
                book = books[agent.id]
                eq = book.cash + sum(
                    pos["qty"] * marks.get(sym, pos["avg_entry"])
                    for sym, pos in book.positions.items()
                )
                equity[agent.id].append({"ts": ts, "equity": eq, "cash": book.cash})

            # New signals from completed bar i → execute next bar
            for agent in self.agents:
                signals: list[Signal] = []
                for sym, idxs in symbol_index_at.items():
                    j = idxs[i]
                    if j is None or j < 30 or symbol_ts[sym][j] != ts:
                        continue
                    hist = series[sym].iloc[: j + 1]
                    signals.append(agent.evaluate(sym, hist))
                pending[agent.id].extend(signals)

        # Fill signals generated on the last in-window decision bar
        for agent in self.agents:
            fills = pending[agent.id]
            pending[agent.id] = []
            self._execute_pending(
                    agent,
                    books[agent.id],
                    fills,
                    series,
                    symbol_index_at,
                    end,
                    timeframe,
                    trades[agent.id], historical_returns, master["ts"].iloc[end],
                )

        # Final mark at window end
        marks = self._marks(series, symbol_index_at, end)
        ts = str(master["ts"].iloc[end])
        for agent in self.agents:
            book = books[agent.id]
            eq = book.cash + sum(
                pos["qty"] * marks.get(sym, pos["avg_entry"])
                for sym, pos in book.positions.items()
            )
            equity[agent.id].append({"ts": ts, "equity": eq, "cash": book.cash})

        # Benchmark buy & hold on SPY (or first symbol) over the same window
        bench_sym = benchmark_symbol if benchmark_symbol in series else master_symbol
        bdf = series[bench_sym]
        b_ts = pd.to_datetime(bdf["ts"], utc=True)
        start_ts = pd.Timestamp(master["ts"].iloc[start])
        end_ts = pd.Timestamp(master["ts"].iloc[end])
        bdf = bdf.loc[b_ts.between(start_ts, end_ts)]
        benchmark_curve = _buy_and_hold_curve(bdf["close"], bdf["ts"], risk.starting_cash)

        # Regime map for trade attribution (entry timestamp → regime)
        regime_by_symbol_ts: dict[str, dict[str, str]] = {}
        regime_dist: dict[str, float] = {}
        for sym, df in series.items():
            if "market_regime" not in df.columns:
                continue
            regime_by_symbol_ts[sym] = {
                str(row["ts"]): str(row["market_regime"]) for _, row in df.iterrows()
            }
        if master_symbol in series and "market_regime" in series[master_symbol].columns:
            mseries = series[master_symbol]
            window_regimes = mseries.loc[mseries["ts"].between(master["ts"].iloc[start], master["ts"].iloc[end]),
                                         "market_regime"]
            regime_dist = regime_distribution(window_regimes)

        results = []
        for agent in self.agents:
            cfg = self.configs.get(agent.id)
            metrics = compute_metrics(
                equity_curve=equity[agent.id],
                trades=trades[agent.id],
                starting_cash=risk.starting_cash,
                timeframe=timeframe,
                benchmark_curve=benchmark_curve,
            )
            by_regime = attribute_trades_by_regime(trades[agent.id], regime_by_symbol_ts)
            results.append(
                {
                    "agent_id": agent.id,
                    "name": agent.name,
                    "strategy_config": cfg.to_dict() if cfg else {"strategy_id": agent.id},
                    "metrics": metrics,
                    "regime_performance": by_regime,
                    "regime_fit": score_regime_fit(by_regime),
                    "trades": trades[agent.id],
                    "equity_curve": equity[agent.id],
                    "open_positions": {
                        sym: {
                            "qty": pos["qty"],
                            "avg_entry": pos["avg_entry"],
                            "stop_loss": pos.get("stop_loss"),
                            "opened_at": pos["opened_at"],
                        }
                        for sym, pos in books[agent.id].positions.items()
                    },
                }
            )

        # Within this run only: cannot infer total lifetime/adaptive trials.
        trial_sharpes = [row["metrics"]["sharpe"] for row in results
                         if row["metrics"]["sharpe"] is not None]
        trial_sd = float(pd.Series(trial_sharpes).std(ddof=1)) if len(trial_sharpes) >= 2 else None
        for row in results:
            metrics = row["metrics"]
            rets = pd.Series([p["equity"] for p in row["equity_curve"]]).pct_change(fill_method=None).dropna()
            pvalue = None
            if metrics["sharpe"] is not None and len(rets) >= 4 and len(trial_sharpes) == len(results):
                pvalue = deflated_sharpe_ratio(metrics["sharpe"], trial_sd, len(results), len(rets),
                    skewness=float(rets.skew()), kurtosis=float(rets.kurt()) + 3,
                    periods_per_year=metrics["periods_per_year"])
            metrics["run_dsr_p_value"] = pvalue
            metrics["run_dsr_trials"] = len(results)
            metrics["run_dsr_scope"] = "within_run_only_iid_assumptions_not_lifetime_adjusted"

        results.sort(
            key=lambda r: (
                r["metrics"]["sharpe"] is not None,
                r["metrics"]["sharpe"] if r["metrics"]["sharpe"] is not None else -999,
                r["metrics"]["total_return_pct"],
            ),
            reverse=True,
        )

        payload = {
            "run_id": self._run_id(symbols, timeframe, start, end),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "code_sha": _git_sha(),
            "timeframe": timeframe,
            "symbols": sorted(series.keys()),
            "benchmark_symbol": bench_sym,
            "warm_up": warm_up,
            "bars_tested": end - start,
            "start_ts": str(master["ts"].iloc[start]),
            "end_ts": str(master["ts"].iloc[end]),
            "test_start_ts": test_start_ts,
            "test_end_ts": test_end_ts,
            "execution_model": "signal_on_bar_close_fill_next_open",
            "risk": asdict(risk),
            "market_regime_distribution": regime_dist,
            "benchmark_curve": benchmark_curve,
            "agents": results,
            "separates_paper_trading": True,
            "look_ahead_bias": False,
        }
        return payload

    def _run_id(self, symbols: list[str], timeframe: str, start: int, end: int) -> str:
        raw = (
            f"{timeframe}|{','.join(sorted(symbols))}|{start}|{end}|{_git_sha() or 'nogit'}"
        )
        return hashlib.sha1(raw.encode()).hexdigest()[:12]

    def _marks(
        self,
        series: dict[str, pd.DataFrame],
        symbol_index_at: dict[str, list[int | None]],
        i: int,
    ) -> dict[str, float]:
        marks: dict[str, float] = {}
        for sym, idxs in symbol_index_at.items():
            j = idxs[i]
            if j is not None:
                marks[sym] = float(series[sym].iloc[j]["close"])
        return marks

    def _bar(
        self,
        series: dict[str, pd.DataFrame],
        symbol_index_at: dict[str, list[int | None]],
        symbol: str,
        i: int,
    ) -> pd.Series | None:
        j = symbol_index_at[symbol][i]
        if j is None:
            return None
        return series[symbol].iloc[j]

    def _execute_pending(
        self, agent: BaseAgent, book: Book, signals: list[Signal],
        series: dict[str, pd.DataFrame], symbol_index_at: dict[str, list[int | None]],
        i: int, timeframe: str, trade_rows: list[dict[str, Any]],
        historical_returns: pd.DataFrame, ts,
    ) -> None:
        risk = self.risk
        by_symbol = {s.symbol: s for s in signals}
        bars = {}
        marks = {}
        for symbol in series:
            bar = self._bar(series, symbol_index_at, symbol, i)
            if bar is None:
                continue
            if pd.Timestamp(bar["ts"]) == pd.Timestamp(ts):
                bars[symbol] = bar
                marks[symbol] = float(bar["open"])
            else:
                # The last completed bar is a valuation mark, never a new fill.
                marks[symbol] = float(bar["close"])
        stopped = set()
        # At open: known trailing stop updates, gaps, and prior-close flat orders.
        for symbol in list(book.positions):
            bar = bars.get(symbol)
            if bar is None:
                continue
            pos = book.positions[symbol]
            signal = by_symbol.get(symbol)
            if signal and signal.side == "long" and signal.stop_loss is not None:
                pos["stop_loss"] = max(float(pos.get("stop_loss") or 0), float(signal.stop_loss))
            open_px = float(bar["open"])
            stop = pos.get("stop_loss")
            # Open-only stop check, before reading intrabar extremes.
            if stop is not None:
                hit, fill, fee, reason = self.execution.process_exit("LONG", float(stop),
                                                                     open_px, open_px, open_px)
                if hit:
                    self._sell(agent.id, book, symbol, open_px, str(bar["ts"]), timeframe, reason,
                               trade_rows, execution=(fill, fee))
                    stopped.add(symbol)
                    continue
            if signal and signal.side == "flat":
                self._sell(agent.id, book, symbol, open_px, str(bar["ts"]), timeframe,
                           signal.reason, trade_rows)

        # New entries at the open. No funding from stops that occur later in this bar.
        longs = [s for s in signals if s.side == "long" and s.symbol not in book.positions
                 and s.symbol not in stopped and s.symbol in bars]
        longs.sort(key=lambda s: (-s.signal_strength, s.symbol))
        past_returns = historical_returns.loc[historical_returns.index < pd.Timestamp(ts)].tail(risk.correlation_window)
        for signal in longs:
            if len(book.positions) >= risk.max_positions:
                break
            bar = bars[signal.symbol]
            self._buy(agent.id, book, signal, float(bar["open"]), str(bar["ts"]),
                      timeframe, trade_rows, marks, past_returns)

        # Resting long stops, including newly opened positions, execute only after opens.
        for symbol in list(book.positions):
            bar = bars.get(symbol)
            if bar is None or book.positions[symbol].get("stop_loss") is None:
                continue
            stop = float(book.positions[symbol]["stop_loss"])
            hit, fill, fee, reason = self.execution.process_exit("LONG", stop, float(bar["open"]),
                         float(bar["high"]), float(bar["low"]))
            if hit:
                ref = min(float(bar["open"]), stop)
                self._sell(agent.id, book, symbol, ref, str(bar["ts"]), timeframe, reason,
                           trade_rows, execution=(fill, fee))

    def _buy(
        self,
        agent_id: str,
        book: Book,
        signal: Signal,
        price: float,
        ts: str,
        timeframe: str,
        trade_rows: list[dict[str, Any]],
        marks: dict[str, float],
        past_returns: pd.DataFrame,
    ) -> None:
        risk = self.risk
        if not (price > 0 and math.isfinite(price)):
            return
        slip = price * (risk.slippage_bps / 10_000)
        fill = price + slip
        stop = signal.stop_loss or (fill * (1 - 0.01 * risk.atr_stop_mult))
        if not (0 < float(stop) < price):
            return  # gap through a planned entry stop: do not open an already-invalid trade
        risk_per_share = max(fill - float(stop), fill * 0.01)
        risk_budget = book.cash * risk.risk_per_trade
        slots = max(1, risk.max_positions - len(book.positions))
        positions = {sym: pos["qty"] * marks.get(sym, pos["avg_entry"])
                     for sym, pos in book.positions.items()}
        total_equity = book.cash + sum(positions.values())
        sector = self.sectors.get(signal.symbol, "UNKNOWN")
        sector_gross = sum(abs(v) for sym, v in positions.items()
                           if self.sectors.get(sym, "UNKNOWN") == sector)
        friction = 1 - price / fill + self.execution.fee_rate
        max_notional = min(book.cash / slots,
                           (total_equity * risk.max_gross_exposure - sum(abs(v) for v in positions.values()))
                           / (1 + risk.max_gross_exposure * friction),
                           (total_equity * risk.max_sector_exposure - sector_gross)
                           / (1 + risk.max_sector_exposure * friction),
                           book.cash / (1 + self.execution.fee_rate))
        qty = min(risk_budget / risk_per_share, max_notional / fill)
        qty = max(0.0, qty)
        if qty * fill < risk.min_notional:
            return
        notional = qty * fill
        fee = notional * (risk.fee_bps / 10_000)
        allowed, _ = self.risk_manager.evaluate_order(signal.symbol, notional,
                    total_equity - notional * friction, positions, past_returns, self.sectors)
        if not allowed or notional + fee > book.cash:
            return
        book.cash -= notional + fee
        book.positions[signal.symbol] = {
            "qty": qty,
            "avg_entry": fill,
            "stop_loss": float(stop),
            "opened_at": ts,
        }
        trade_rows.append(
            {
                "agent_id": agent_id,
                "symbol": signal.symbol,
                "side": "BUY",
                "qty": qty,
                "price": fill,
                "fee": fee,
                "slippage": slip,
                "stop_loss": float(stop),
                "reason": signal.reason,
                "timeframe": timeframe,
                "ts": ts,
                "signal_strength": signal.signal_strength,
            }
        )

    def _sell(
        self,
        agent_id: str,
        book: Book,
        symbol: str,
        price: float,
        ts: str,
        timeframe: str,
        reason: str,
        trade_rows: list[dict[str, Any]],
        *, execution: tuple[float, float] | None = None,
    ) -> None:
        risk = self.risk
        pos = book.positions.pop(symbol, None)
        if not pos:
            return
        fill, fee_per_unit = execution if execution is not None else self.execution.market_exit("LONG", price)
        slip = price - fill
        notional = pos["qty"] * fill
        fee = pos["qty"] * fee_per_unit
        book.cash += notional - fee
        trade_rows.append(
            {
                "agent_id": agent_id,
                "symbol": symbol,
                "side": "SELL",
                "qty": pos["qty"],
                "price": fill,
                "fee": fee,
                "slippage": slip,
                "stop_loss": pos.get("stop_loss"),
                "reason": reason,
                "timeframe": timeframe,
                "ts": ts,
                "signal_strength": None,
            }
        )


def write_backtest_result(payload: dict[str, Any], directory: Path = BACKTEST_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{payload['run_id']}.json"
    path.write_text(json.dumps(payload, indent=2))
    latest = directory / "latest.json"
    # Compact latest for API (drop full equity points beyond 400)
    compact = json.loads(json.dumps(payload))
    for agent in compact.get("agents", []):
        curve = agent.get("equity_curve") or []
        if len(curve) > 400:
            step = max(1, len(curve) // 400)
            agent["equity_curve"] = curve[::step]
        # keep trade count but trim trade list in latest
        trades = agent.get("trades") or []
        if len(trades) > 80:
            agent["trades"] = trades[-80:]
    if compact.get("benchmark_curve") and len(compact["benchmark_curve"]) > 400:
        step = max(1, len(compact["benchmark_curve"]) // 400)
        compact["benchmark_curve"] = compact["benchmark_curve"][::step]
    latest.write_text(json.dumps(compact, indent=2))
    public = Path(ROOT) / "public" / "data" / "backtests" / "latest.json"
    public.parent.mkdir(parents=True, exist_ok=True)
    public.write_text(json.dumps(compact))
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="TrendLab deterministic backtest engine")
    parser.add_argument("--symbols", nargs="*", default=SYMBOLS)
    parser.add_argument("--timeframe", default=DEFAULT_TIMEFRAME)
    parser.add_argument("--warm-up", type=int, default=220)
    parser.add_argument("--benchmark", default="SPY")
    args = parser.parse_args()

    store = Store()
    available = store.list_symbols_with_data(args.timeframe)
    symbols = [s for s in args.symbols if s in available]
    if not symbols:
        raise SystemExit(f"No candle data for timeframe {args.timeframe}. Run collect first.")

    engine = BacktestEngine(store)
    result = engine.run(
        symbols=symbols,
        timeframe=args.timeframe,
        warm_up=args.warm_up,
        benchmark_symbol=args.benchmark,
    )
    path = write_backtest_result(result)
    summary = {
        "run_id": result["run_id"],
        "path": str(path),
        "start_ts": result["start_ts"],
        "end_ts": result["end_ts"],
        "bars_tested": result["bars_tested"],
        "leaderboard": [
            {
                "agent_id": a["agent_id"],
                "total_return_pct": a["metrics"]["total_return_pct"],
                "sharpe": a["metrics"]["sharpe"],
                "max_drawdown_pct": a["metrics"]["max_drawdown_pct"],
                "trade_count": a["metrics"]["trade_count"],
                "alpha_pct": a["metrics"]["alpha_pct"],
            }
            for a in result["agents"]
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
