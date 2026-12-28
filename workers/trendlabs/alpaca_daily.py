"""Read-only, bounded daily stock data from Alpaca; no provider fallback."""
from datetime import datetime, timezone
import os
import re
import numpy as np
import pandas as pd
import requests


def fetch_daily(symbol, start, end, feed="iex", max_pages=5):
    if not re.fullmatch(r"[A-Z][A-Z0-9.]{0,9}", symbol) or feed not in {"iex", "sip"}:
        raise ValueError("Invalid symbol/feed")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.tzinfo is not None or end.tzinfo is not None or start.normalize()!=start or end.normalize()!=end:
        raise ValueError("Specify calendar dates without times")
    if end <= start or end > pd.Timestamp(datetime.now(timezone.utc).date()):
        raise ValueError("End is exclusive and must not exceed the current UTC day")
    key=os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_ID")
    secret=os.getenv("ALPACA_API_SECRET") or os.getenv("APCA_API_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError("Private Alpaca market-data credentials are missing")
    headers={"APCA-API-KEY-ID":key,"APCA-API-SECRET-KEY":secret}
    params={"timeframe":"1Day","start":start.strftime("%Y-%m-%dT00:00:00Z"),
            "end":end.strftime("%Y-%m-%dT00:00:00Z"),"adjustment":"split","feed":feed,
            "sort":"asc","limit":10000}
    seen=set(); rows=[]
    url=f"https://data.alpaca.markets/v2/stocks/{symbol}/bars"
    for _ in range(max_pages):
        try:
            r=requests.get(url,headers=headers,params=params,timeout=30,allow_redirects=False)
        except requests.RequestException:
            raise RuntimeError("Alpaca connection failed; no fallback") from None
        if r.status_code != 200:
            raise RuntimeError(f"Alpaca data HTTP {r.status_code}; no fallback")
        payload=r.json(); rows.extend(payload.get("bars") or [])
        token=payload.get("next_page_token")
        if not token: break
        if token in seen: raise RuntimeError("Repeated Alpaca page token")
        seen.add(token); params["page_token"]=token
    else: raise RuntimeError("Alpaca page cap reached; refusing partial data")
    if not rows: raise RuntimeError("Alpaca returned no bars")
    df=pd.DataFrame(rows).rename(columns={"t":"ts","o":"open","h":"high","l":"low","c":"close","v":"volume"})
    dates=pd.to_datetime(df.ts,utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    df["ts"]=dates.dt.tz_localize("UTC")
    df=df[["ts","open","high","low","close","volume"]].sort_values("ts").reset_index(drop=True)
    df=df.loc[(df.ts>=start.tz_localize("UTC")) & (df.ts<end.tz_localize("UTC"))].copy()
    numeric=df[["open","high","low","close","volume"]].astype(float)
    if df.empty or df.ts.duplicated().any() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Empty, repeated, or invalid daily bars")
    if (numeric[["open","high","low","close"]]<=0).any().any() or (numeric.volume<0).any() or (numeric.high<numeric[["open","low","close"]].max(axis=1)).any() or (numeric.low>numeric[["open","high","close"]].min(axis=1)).any():
        raise ValueError("Invalid OHLCV bars")
    df["symbol"]=symbol; df["timeframe"]="1d"; df["source"]=f"alpaca:{feed}"; df["adjusted"]=True
    return df.reset_index(drop=True)


def decision_bars(frame):
    """Use midnight following the exchange date, after completion and before next regular session.

    This is an overnight decision schedule, not the exchange's exact close time.
    No same-day fill or intraday claim is made; early closes are conservative too.
    """
    bars=frame[["ts","open","close"]].copy()
    bars["ts"]=(pd.to_datetime(bars.ts,utc=True)+pd.Timedelta(days=1)).astype(str)
    return bars
