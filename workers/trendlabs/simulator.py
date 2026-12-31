"""Long-only historical paper broker with shared causal execution/risk controls.

This persists only local simulated trades; there is no live order routing.
"""
from __future__ import annotations

from datetime import datetime, timezone

from trendlabs.agents import build_agents
from trendlabs.backtest import BacktestEngine
from trendlabs.config import FEE_BPS, MAX_POSITIONS, RISK_PER_TRADE, SLIPPAGE_BPS, STARTING_CASH
from trendlabs.db import Store
from trendlabs.indicators import enrich
from trendlabs.strategy_config import RiskConfig
from trendlabs.trends import detect_trend_events


class PaperSimulator:
    def __init__(self, store: Store) -> None:
        self.store = store
        self.agents = build_agents()

    def run(self, symbols: list[str], timeframe: str = "1h", warm_up: int = 220) -> dict:
        risk = RiskConfig(starting_cash=STARTING_CASH, max_positions=MAX_POSITIONS,
                          risk_per_trade=RISK_PER_TRADE, fee_bps=FEE_BPS,
                          slippage_bps=SLIPPAGE_BPS)
        payload = BacktestEngine(self.store, risk=risk, agents=self.agents).run(
            symbols, timeframe, warm_up)
        trade_rows, equity_rows, leaderboard = [], [], []
        now = datetime.now(timezone.utc).isoformat()
        # Calculate replay completely before replacing existing simulated records.
        for agent in payload["agents"]:
            aid = agent["agent_id"]
            for t in agent["trades"]:
                key = f'{aid}:{t["symbol"]}:{t["side"]}:{t["ts"]}:{timeframe}'
                trade_rows.append((aid, t["symbol"], t["side"], t["qty"], t["price"],
                                   t["fee"], t["slippage"], t["stop_loss"], t["reason"],
                                   timeframe, t["ts"], key))
            for point in agent["equity_curve"]:
                equity_rows.append((aid, point["ts"], point["cash"], point["equity"]))
            last = agent["equity_curve"][-1]
            leaderboard.append({"agent_id": aid, "name": agent["name"],
                                "equity": last["equity"],
                                "return_pct": (last["equity"] / STARTING_CASH - 1)*100,
                                "positions": len(agent["open_positions"]), "cash": last["cash"]})
        # Replace paper-only book atomically, never mutate research backtests or live orders.
        with self.store.connect() as conn:
            conn.execute("DELETE FROM trades")
            conn.execute("DELETE FROM positions")
            conn.execute("DELETE FROM equity_snapshots")
            conn.execute("UPDATE agents SET cash = ?, updated_at = ?", (STARTING_CASH, now))
            conn.executemany("""
                INSERT INTO trades (agent_id, symbol, side, qty, price, fee, slippage,
                    stop_loss, reason, timeframe, ts, idempotency_key)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", trade_rows)
            conn.executemany("""
                INSERT INTO equity_snapshots (agent_id, ts, cash, equity) VALUES (?, ?, ?, ?)
                """, equity_rows)
            for agent in payload["agents"]:
                aid = agent["agent_id"]
                conn.execute("UPDATE agents SET cash = ?, updated_at = ? WHERE id = ?",
                             (agent["equity_curve"][-1]["cash"], now, aid))
                for symbol, pos in agent["open_positions"].items():
                    conn.execute("""
                        INSERT INTO positions (agent_id, symbol, qty, avg_entry, stop_loss, opened_at)
                        VALUES (?, ?, ?, ?, ?, ?)""",
                        (aid, symbol, pos["qty"], pos["avg_entry"], pos["stop_loss"], pos["opened_at"]))
        for symbol in payload["symbols"]:
            for event in detect_trend_events(symbol, timeframe,
                                             enrich(self.store.load_candles(symbol, timeframe))):
                self.store.insert_trend_event(event)
        self.store.set_meta("last_simulation", now)
        self.store.set_meta("simulation_timeframe", timeframe)
        leaderboard.sort(key=lambda x: x["equity"], reverse=True)
        return {"symbols": payload["symbols"], "timeframe": timeframe,
                "bars": payload["bars_tested"] + 1, "trades": len(trade_rows),
                "leaderboard": leaderboard, "execution_model": payload["execution_model"]}
