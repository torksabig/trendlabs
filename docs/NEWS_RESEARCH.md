# News research MVP (paper research, no orders)

Run from workers (same Python environment as existing TrendLabs):

```sh
python -m trendlabs.news alpaca --symbols QQQ AAPL --start 2026-01-01 --end 2026-01-08 --help
python -m trendlabs.news sec --cik 320193 --symbol AAPL > sec.json
python -m trendlabs.news macro --series CPIAUCSL --vintage 2026-12-24 > macro.json
python -m trendlabs.news evaluate --bars closed-bars.csv --events events.json --symbol QQQ
```

Alpaca needs existing ALPACA_API_KEY and ALPACA_API_SECRET with news entitlement.
SEC requires TRENDLAB_SEC_USER_AGENT with a real contact string, and reads only
the recent submissions endpoint for a specified issuer. Longer histories require
additional official archives; do not treat lack of recent filings as no events.
FRED requires FRED_API_KEY; input the historical ALFRED vintage, not today's revised
series. Date-only macro observations conservatively become available the next UTC day;
they are not intraday surprises or sentiment. No keys are created or echoed.
The CLI emits a JSON array, combine arrays offline; no automatic ingestion is enabled.
Use only licensed public headline metadata and source links, not full article bodies.
No live Alpaca/SEC/FRED credentials or market results were validated in this patch.

Sources: https://docs.alpaca.markets/us/docs/historical-news-data,
https://www.sec.gov/search-filings/edgar-application-programming-interfaces,
https://fred.stlouisfed.org/docs/api/fred/series_observations.html.
DMCharts is a separate manual visualization/replay lane: its authorized Pine MCP can
test indicators, but no scraping, bulk calls or trading. QQQ CFD data is not Nasdaq ETF data.

The optional classify(event, provider, model) interface uses an explicitly supplied
existing LLMProvider (for example Qwen via configured local Ollama) with bounded
JSON classification and deterministic fallback. CLI defaults to rules, not paid inference.
Only public headline/ticker tags are shared. Classifier outputs are research features
not ground truth; deduplication retains source IDs and version timestamp. Current
Alpaca article versions become eligible only after max(created,updated), never at
the original publication time if revised. Historical vendor availability/latency
still needs verification and live ingestion receipt time should be captured separately.

The CSV must contain ts (timezone-qualified **bar completion** time) and close;
never feed start-of-bar exchange timestamps unmodified. Bars sorted strictly ascending.
No event at or after the decision timestamp contributes. Same event ID contributes
only its latest version known at that timestamp. Evaluation purges training labels
overlapping the test split and compares fixed price features against price+news on
identical rows, with log loss and accuracy. This is diagnostic only; not P&L,
not a trade recommendation, no automatic strategy promotion or order execution.
Use multiple untouched folds and benchmark actual historical availability before
making any efficacy claim.

To explicitly opt into local Qwen headline classification, append
`--classify ollama --model <installed-model>` to an ingestion command.
No auto-selection, cloud fallback, or order access. This optional live model path
was not run; the mock tests validate its JSON guard/fallback.

## Portable Colab research

Open `notebooks/TrendLabs_Alpaca_News_Research.ipynb` in personal Colab.
It checks private named secrets without displaying them, downloads only
bounded read-only historical bars/news, and optionally adds issuer SEC data
using a contact string. SEC 403 or missing credentials stop without fallback.
An optional eight-headline local Qwen GGUF sample requires an existing GPU
model and llama-cpp runtime; no model download or cloud billing is triggered.

When open prices are available, the cost comparison uses a fixed overnight
signal, next-session open and horizon close. Nonoverlapping held-out blocks,
a fixed probability threshold of 0.55 and 5bps fee plus 5bps slippage each
side apply equally to both models. It is an exploratory paper comparison,
not a strategy promotion. The source remains explicitly Alpaca IEX/SIP.
