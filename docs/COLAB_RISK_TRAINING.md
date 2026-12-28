# Colab risk-aware model research

Use [the notebook](../notebooks/TrendLabs_risk_aware_training.ipynb) in the personal TrendLabs Google account. It is not a production broker or automated trading strategy. The reproducible CPU entry point is:

```bash
PYTHONPATH=workers python -m trendlabs.colab_training --data /path/to/TrendLabs-data-v1 --out /path/to/private-results
```

This consumes the train and validation files from the separately supplied data package. It does not read the sealed test files, commit market data, or call any hosted LLM. Run it before every training experiment. The panel folds use unique timestamp groups, and remove training labels that end on or after the first validation timestamp, with a five-observed-timestamp gap between validation folds. Each of four categories is evaluated separately using a prior-class dummy classifier and a fixed histogram gradient booster. The data labels are forward close outcomes, **not execution returns**; do not aggregate them into a backtest return series.

The current data-v1 run prepared 3,267 instruction-training rows (2,922 originals plus 345 synthetic deterministic risk cases) and 588 validation rows (496 originals plus 92 new). These include adverse gap fills, gross/sector/correlation gates, benchmark arithmetic, DSR assumptions, and purged fold bounds. The synthetic rows are not observations about market behavior. The same production module creates the reference answers. Train/validation prompts and IDs are disjoint.

The optional Qwen 27B QLoRA cell is off by default, capped at 60 updates, and requires a compatible runtime with at least 36 GiB free GPU RAM and 65 GiB disk. It loads a separate 4-bit Transformers base (not the Q8 inference GGUF), masks prompt tokens, and evaluates loss and a fixed risk-answer sample before/after. GPU compatibility and training have not been verified. A saved adapter is experimental; it must pass full answer-quality and held-out evaluation before use. Source weights: https://huggingface.co/Qwen/Qwen3.8-27B. No proprietary training data is committed. Never enable real trading from this notebook.

The authoritative execution/risk controls stay in Python at inference time. The LLM should explain and request deterministic results rather than replace them.
