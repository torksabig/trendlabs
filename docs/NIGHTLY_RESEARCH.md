# Gemini nightly quantitative research (paper only)

This is the bounded nightly loop, not a live execution system. TrendLabs already
has a deterministic strategy simulator, an experiment engine and a purged
walk-forward XGBoost prediction engine; the new job orchestrates them without
touching forward paper books, credentials for brokers or production configs.

## What happens at 03:15 UTC (05:15 Helsinki in winter, 06:15 in summer)

1. Fetch read-only Alpaca daily OHLCV (default IEX, no fallback) for the existing 12-symbol universe. Require at least
   850 common completed daily sessions; cap at the latest 1,000. Fail on missing
   symbols or stale data. Hash the exact aligned data.
2. Restore the retained aggregate research history from the latest successful
   main-branch nightly artifact. Skip model calls if there is no new completed
   market session or all 22 catalog candidates have been tried.
3. Rebuild the point-in-time prediction dataset and retrain XGBoost inside the
   existing purged chronological folds (5-day purge, 252 minimum train days,
   63 test days). Keep the existing fixed V1 gate. This is diagnostic retraining,
   not a deployed model update.
4. Send one bounded Gemini request: public committed dashboard metrics (capped
   trade sample, not the full ledger), fresh numerical XGBoost metrics, recent
   aggregate experiment history, and remaining catalog IDs. Gemini supplies one
   candidate ID and a falsifiable hypothesis; it cannot change the comparison
   protocol, risk, transaction costs, source files, or invoke tools.
5. Python runs the existing walk-forward comparison with the same default
   control, one allowlisted variant parameter, and non-overlapping 60-bar test
   windows. Both sides use identical 5bps fees + 5bps slippage per side;
   repeat with 10 + 10bps. Require at least five comparable folds and twelve
   trades on both sides, a passing existing risk/Sharpe gate, positive variant
   net return and no lower total return than control under both cost settings.
   A candidate passing remains **candidate_for_review**, not accepted for live
   or forward paper use. Missing metrics produce insufficient.
6. Save the Markdown morning report, JSON report and rolling experiment memory
   as a GitHub Actions artifact. Memory consists of aggregate results, including
   rejections; previous model prose is never fed back to the model. A failed
   run cannot replace successful memory. Artifacts expire after 30 days;
   extended inactivity requires an explicit new history or an approved durable
   private store.

## Enable (owner setup)

1. Create a key in [Google AI Studio](https://aistudio.google.com/apikey) for an
   explicitly unbilled project. Check its available free-tier quota (availability
   depends on project/account). Do not paste the key into chat, terminal history,
   code, Git or browser URL.
2. Add **GEMINI_API_KEY** in [repository Actions secrets](https://github.com/torksabig/trendlabs/settings/secrets/actions).
   Market-data-only Alpaca credentials (ALPACA_API_KEY and ALPACA_API_SECRET) are also required; the code calls only the data endpoint. Never configure a live trading account or key for this workflow.
3. Confirm the model in the project's model selector before enabling. The new
   workflow defaults to `gemini-3.5-flash-lite`; configure repository Actions
   variable `TRENDLAB_GEMINI_MODEL` if a different eligible model is required.
   See [Google model docs](https://aistudio.google.com/docs/models) and
   [pricing](https://aistudio.google.com/docs/pricing). A Google consumer
   subscription does not guarantee API quota. If free quota is unavailable,
   stop; do not activate billing automatically.
4. Merge reviewed code to main, then set repo Actions variable
   **TRENDLAB_NIGHTLY_RESEARCH=true**. The workflow is disabled otherwise.
   First run manually in Actions -> TrendLabs nightly paper research and verify
   the actual Gemini request, data source, tests and report.
5. Open that workflow's run summary or download trendlabs-nightly-research
   for the previous completed run. The same schedule writes a morning report
   after each new session. Set the enable variable to false to stop.

The repo is public: Actions logs/artifacts can be accessible to others. The job
only receives public market aggregates, model-selected hypotheses and simulated
metrics; no private personal trades, proprietary data, API keys, raw price
series, or account information in its reports. Use a private storage workflow
before incorporating any non-public materials.

## Limitations and safeguards

Historical repeated experiments are adaptively selected using prior fold
results: those reused windows are exploratory, **not an untouched validation
set**. The fixed current universe has survivorship bias, and simulated fills,
costs and slippage may not match obtainable executions. A stronger candidate
needs pre-registration and a genuinely subsequent untouched paper test.
No live performance/revenue guarantee. A report's XGB gate is a research gate,
not an order. The workflow has contents/read and actions/read permissions, no
write/push and no live-broker credential. It uses a fresh temporary SQLite
database. No automatic changes to the existing hourly paper-simulation workflow.

## Local verification without an API key

```bash
cd workers
python -m unittest trendlabs.test_nightly_research trendlabs.test_llm_providers
```

Unit tests mock Gemini and exercise allowlist, fixed costs, trade gate, missing
folds, stale/current market session filtering, experiment memory, no fallback,
token ceiling, and the API-key header. Real provider auth and market freshness
are only verified after the owner enables a manual run. A historical fixture
validation must be labeled as such, never current market results.
