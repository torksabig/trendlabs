"""Daily research only. No broker, database or production book writes."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data/prediction_engine/pe_dataset_v2.parquet"


def forecasts(close, high, low):
    log = np.log(close)
    vol = log.diff().pow(2).ewm(alpha=.06, adjust=False).mean().pow(.5).replace(0, np.nan)
    spread = log.ewm(span=20, adjust=False).mean() - log.ewm(span=100, adjust=False).mean()
    trend = (spread / (vol * np.sqrt(80))).clip(0, 2).fillna(0)
    momentum = (close.shift(5) / close.shift(126) - 1) / vol
    momentum[["SPY", "QQQ"]] = 0
    momentum.loc[~(close.SPY > close.SPY.rolling(200).mean())] = 0
    tr = np.maximum(high, close.shift()) - np.minimum(low, close.shift())
    stop = high.rolling(20).max() - 3 * tr.ewm(alpha=1/14, adjust=False).mean()

    def top(scores):
        return scores.where(scores.rank(axis=1, ascending=False, method="first") <= 3, 0).fillna(0)

    return top(trend)/6, (top(momentum) > 0)/3, stop


def replay(bars, targets, bps, delay=0, stops=None, buffered=False, hold=False, dates_week=None):
    """Dollar holdings at each close. Execute reductions before pro-rata purchases."""
    op, hi, lo, cl = bars
    cost = bps / 10000
    cash = 10000.
    qty = np.zeros(cl.shape[1])
    trail = np.zeros_like(qty)
    curve = [cash]
    turnover = 0.
    exits = 0
    for i in range(200, len(cl)):
        t = i - 1 - delay
        price = op[i]
        rebalance = t >= 199 and (not hold or t == 199)
        if stops is not None and t >= 199:
            trail = np.where(qty > 0, np.maximum(trail, stops[t]), 0)
            rebalance &= t == 199 or dates_week[t] != dates_week[t-1]
        if rebalance:
            equity = cash + qty @ price
            target = targets[t] * equity / price
            if buffered:
                target = np.where(abs(target-qty) > .15*qty, target, qty)
            if stops is not None:
                trail = np.maximum(trail, stops[t])
                target[price <= trail] = 0
            sell = np.maximum(qty-target, 0)
            exits += int(((qty > 0) & (target == 0)).sum())
            cash += (sell @ price)*(1-cost)
            buy = np.maximum(target-qty, 0)
            buy *= min(1., max(cash, 0.) / max((buy @ price)*(1+cost), 1e-12))
            cash -= (buy @ price)*(1+cost)
            turnover += (sell+buy) @ price / equity
            qty += buy-sell
        if stops is not None:
            hit = (qty > 0) & (lo[i] <= trail)
            proceeds = qty[hit] @ np.minimum(price, trail)[hit]
            turnover += proceeds / (cash + qty @ price)
            cash += proceeds*(1-cost)
            exits += int(hit.sum())
            qty[hit] = 0
        curve.append(cash + qty @ cl[i])
    r = np.diff(curve)/curve[:-1]
    return dict(cagr_pct=round(100*((curve[-1]/curve[0])**(252/len(r))-1), 2),
                sharpe=round(float(r.mean()/r.std(ddof=1)*np.sqrt(252)), 3) if r.std() else None,
                drawdown_pct=round(float((curve/np.maximum.accumulate(curve)-1).min()*100), 2),
                closed_positions=exits, turnover=round(float(turnover), 2))


def main():
    fields = ["open", "high", "low", "close"]
    data = pd.read_parquet(DATA, columns=["ts", "symbol", *fields])
    panel = data.pivot(index="ts", columns="symbol", values=fields).sort_index().dropna()
    panel = panel.iloc[:3*len(panel)//4]
    op, high, low, close = [panel[k] for k in fields]
    if close.shape[1] != 12 or not np.isfinite(panel.values).all() or (panel <= 0).any().any():
        raise ValueError("Invalid daily panel")
    weeks = close.index.tz_localize(None).to_period("W").asi8
    bars = [v.to_numpy() for v in (op, high, low, close)]
    trend, weekly, stop = forecasts(close, high, low)
    ew = np.ones_like(close)/12
    spy = np.zeros_like(close)
    spy[:, close.columns.get_loc("SPY")] = 1
    print("Development only", close.index[200], close.index[-1])
    for name, weights, options in [
        ("ema_vol_cta", trend.values, dict(buffered=True)),
        ("cs_tsmom_weekly", weekly.values, dict(stops=stop.values, dates_week=weeks)),
        ("EW12", ew, dict(hold=True)), ("SPY", spy, dict(hold=True))
    ]:
        for bps, delay in [(0,0), (5,0), (10,0), (20,0), (50,0), (10,1)]:
            print(name, bps, delay, json.dumps(replay(bars, weights, bps, delay, **options)))


if __name__ == "__main__":
    main()
