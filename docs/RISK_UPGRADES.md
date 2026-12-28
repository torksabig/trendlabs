# Paper research risk & execution controls

This upgrade is a **paper-only research implementation**, not investment advice or production brokerage software. No component submits orders. No performance is promised. All current results must be regenerated to compare the new execution model with the old one; do not combine legacy and new histories as if identical.

## Execution

- Decisions are made at completed-bar close; pending orders wait for the next observed bar open for that symbol. A union timestamp clock avoids using an old bar for a new fill or silently skipping a valid bar on another symbol.
- Stops resting before the open fill at the worse of stop and actual gap open, minus long exit slippage (plus short exit slippage). If there is a scheduled flat exit it executes at the open before later intrabar stops. Newly opened positions can stop on the same bar. No income from intrabar stops can fund an earlier same-bar open order. A gap through a planned entry stop rejects that long entry. Trailing stops are set only from signals available at the previous close.
- `ExecutionEngine.process_exit` returns the fee **per unit**; the fill recorder multiplies by quantity once and does not apply slippage a second time. OHLC cannot model exact fill queues, liquidity, spreads, auction availability, price limits or corporate actions. The helper also supports short-stop arithmetic; historical replay remains long-only.
- The scheduled local paper simulation now reuses the same historical replay and risk manager; it replaces the simulated book only after successful computation.

## Exposure

`RiskConfig` adds max gross 100%, max gross per sector 40%, max directional pairwise correlation .75, trailing 60 observations with at least 20 overlapping valid return pairs. Current notionals are signed currency values; absolute notionals drive gross and sector exposure. Direction-adjusted correlation blocks co-moving risk (same sign positions and positive correlation, or opposite positions and negative correlation). No data, insufficient paired history, or undefined correlation blocks incremental multi-position entries. Unknown sectors share an `UNKNOWN` concentration bucket. Historical prices are aligned without forward filling and only completed returns strictly before the fill are available to the gate. Equity includes prior holdings marked at the open and estimated entry costs are accounted for. These are entry-time limits: price moves can change concentrations afterward. No forced liquidation solely from valuation changes.

## Benchmark and statistical evidence

- Existing `alpha_pct` is retained for compatibility; it means **cumulative excess return**, not CAPM alpha. The report additionally includes annual arithmetic CAPM alpha with risk-free rate assumed zero, beta, tracking error, information ratio, annual excess return, and paired observations. Benchmark and strategy equity levels match on timestamps before returns are computed; unequal bar intervals are excluded. Insufficient/degenerate data returns null, not fabricated zero/one.
- `deflated_sharpe_ratio` returns a one-sided p-value (1 − DSR confidence). It uses the estimated across-trial Sharpe standard deviation in the expected maximum, consistent annualization, and adjustment for skewness and Pearson kurtosis. Single trials use the probabilistic Sharpe formula, not a fake p=0; unknown or degenerate multi-trial dispersion yields null. `run_dsr_p_value` is a within-run diagnostic, not correction for previous adaptive experiments. IID, sampling distribution and effective independent trial assumptions can be unreliable for serially correlated markets. A p-value does not prove a future edge. Do not select or promote strategies from that field alone, and use an untouched holdout and full trial registry before making an inferential claim.
- The older predictive quintile simulation uses precomputed forward return labels and is a distinct diagnostic, not an OHLC stop simulator. Do not interpret that report as risk-managed trade P&L.

## Training leakage and Colab

`purged_walk_forward_folds` yields expanding chronological train + validation indices with past-only training. Purge removes prior label overlap, and embargo creates gaps between validation windows. Optional label endpoint indices enforce true horizon clearance. For a panel, split **unique timestamps**, then map indices back to all assets on each date. Input features and normalizers must be fit only on training rows. Both the single-symbol trainer and newly exported prediction panels retain exact label-end timestamps, allowing training rows to be removed if the target touches the validation/test date. Older prediction exports lacking these endpoints use only their documented fixed horizon date purge; rebuild them before relying on exact endpoint protection. Existing test dates must never inform parameter selection.

`assert_no_data_leakage` (alias `test_no_data_leakage`) checks prefix invariance against both truncation and future OHLCV changes. The test suite checks real feature output and a deliberately leaking negative control; no test proves arbitrary vendor data point-in-time availability. GitHub Actions runs all research tests on every push and pull request. The Colab evaluation should import these functions, run tests before fitting, and preserve a separate locked outer test. Class labels and forward-close returns alone do not provide executable trade or risk-managed P&L; raw execution-aligned OHLC, turnover and charges are needed.

Run locally in the repository:

```bash
cd workers
python -m pip install -r requirements.txt
python -m unittest discover -s trendlabs -p 'test_*.py'
```
