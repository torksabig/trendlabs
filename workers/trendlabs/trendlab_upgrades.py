"""Reusable, paper-only quantitative research guardrails.

All notionals are signed currency amounts; ratios and returns are decimals.
A stop order models an assumed fill, not a guarantee of liquidity.
"""
from __future__ import annotations

import math
from statistics import NormalDist
from typing import Callable, Iterator, Sequence

import numpy as np
import pandas as pd


class ExecutionEngine:
    def __init__(self, slippage_bps: float = 5., fee_bps: float = 5.) -> None:
        if not (math.isfinite(slippage_bps) and 0 <= slippage_bps < 10000 and
                math.isfinite(fee_bps) and 0 <= fee_bps < 10000):
            raise ValueError("Invalid execution costs")
        self.slippage = slippage_bps / 10000
        self.fee_rate = fee_bps / 10000

    def market_exit(self, position_type: str, price: float) -> tuple[float, float]:
        """Return slippage-adjusted price and fee per unit."""
        if position_type not in {"LONG", "SHORT"} or not math.isfinite(price) or price <= 0:
            raise ValueError("Invalid market exit")
        fill = price * (1 - self.slippage if position_type == "LONG" else 1 + self.slippage)
        return fill, fill * self.fee_rate

    def process_exit(self, position_type: str, stop_price: float, bar_open: float,
                     bar_high: float, bar_low: float) -> tuple[bool, float, float, str]:
        """Return triggered, fill price, fee *per unit*, reason; use prior-known stops."""
        if position_type not in {"LONG", "SHORT"}:
            raise ValueError("Unknown position direction")
        if not all(math.isfinite(v) and v > 0 for v in (stop_price, bar_open, bar_high, bar_low)):
            raise ValueError("Invalid stop or bar prices")
        if not bar_low <= bar_open <= bar_high:
            raise ValueError("Invalid OHLC ordering")
        if position_type == "LONG" and bar_low <= stop_price:
            gap = bar_open < stop_price
            fill, fee = self.market_exit(position_type, min(bar_open, stop_price))
            return True, fill, fee, "STOP_GAP_DOWN" if gap else "STOP_HIT"
        if position_type == "SHORT" and bar_high >= stop_price:
            gap = bar_open > stop_price
            fill, fee = self.market_exit(position_type, max(bar_open, stop_price))
            return True, fill, fee, "STOP_GAP_UP" if gap else "STOP_HIT"
        return False, 0., 0., "NONE"


class RiskManager:
    """Pre-trade controls on gross absolute notionals and directional return correlation."""
    def __init__(self, max_gross_exposure: float = 1., max_sector_exposure: float = .40,
                 max_pairwise_corr: float = .75, *, min_correlation_pairs: int = 20,
                 correlation_window: int = 60) -> None:
        if not (math.isfinite(max_gross_exposure) and max_gross_exposure > 0 and
                math.isfinite(max_sector_exposure) and max_sector_exposure > 0 and
                0 <= max_pairwise_corr <= 1 and
                2 <= min_correlation_pairs <= correlation_window):
            raise ValueError("Invalid exposure configuration")
        self.max_gross_exposure = max_gross_exposure
        self.max_sector_exposure = max_sector_exposure
        self.max_pairwise_corr = max_pairwise_corr
        self.min_correlation_pairs = min_correlation_pairs
        self.correlation_window = correlation_window

    def evaluate_order(self, candidate_symbol: str, candidate_notional: float,
                       total_equity: float, current_positions: dict[str, float],
                       returns_df: pd.DataFrame, symbol_sector_map: dict[str, str],
                       *, as_of=None) -> tuple[bool, str]:
        if (not math.isfinite(total_equity) or total_equity <= 0 or
                not math.isfinite(candidate_notional) or candidate_notional == 0 or
                any(not math.isfinite(v) for v in current_positions.values())):
            return False, "REJECT_INVALID_NOTIONAL_OR_EQUITY"
        positions = dict(current_positions)
        positions[candidate_symbol] = positions.get(candidate_symbol, 0.) + candidate_notional
        positions = {s: n for s, n in positions.items() if n != 0}
        # Risk-reducing closes should not be prevented by entry gates.
        old = current_positions.get(candidate_symbol, 0.)
        new = positions.get(candidate_symbol, 0.)
        if old and abs(new) < abs(old) and (new == 0 or new * old > 0):
            return True, "RISK_REDUCING"
        if sum(abs(v) for v in positions.values()) > total_equity * self.max_gross_exposure + 1e-8:
            return False, "REJECT_MAX_GROSS_EXPOSURE"
        sector = symbol_sector_map.get(candidate_symbol) or "UNKNOWN"
        sector_gross = sum(abs(v) for s, v in positions.items()
                           if (symbol_sector_map.get(s) or "UNKNOWN") == sector)
        if sector_gross > total_equity * self.max_sector_exposure + 1e-8:
            return False, f"REJECT_SECTOR_LIMIT_{sector}"
        # Correlation must be calculated from observations available at the decision.
        frame = returns_df.sort_index()
        if as_of is not None:
            frame = frame.loc[frame.index <= as_of]
        frame = frame.tail(self.correlation_window)
        for symbol, notional in positions.items():
            if symbol == candidate_symbol:
                continue
            if candidate_symbol not in frame or symbol not in frame:
                return False, f"REJECT_CORRELATION_DATA_{symbol}"
            pair = frame[[candidate_symbol, symbol]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(pair) < self.min_correlation_pairs:
                return False, f"REJECT_CORRELATION_DATA_{symbol}"
            corr = pair.iloc[:, 0].corr(pair.iloc[:, 1])
            if not math.isfinite(corr):
                return False, f"REJECT_CORRELATION_DATA_{symbol}"
            adjusted = corr * np.sign(new) * np.sign(notional)
            if adjusted > self.max_pairwise_corr:
                return False, f"REJECT_CORRELATION_{symbol}_{adjusted:.2f}"
        return True, "APPROVED"


def compute_benchmark_analytics(strategy_returns: pd.Series, benchmark_returns: pd.Series,
                                periods_per_year: float = 252., risk_free_rate: float = 0.) -> dict:
    """Annualized arithmetic CAPM on paired period returns; annual RF rate, not percent."""
    if not math.isfinite(periods_per_year) or periods_per_year <= 0 or not math.isfinite(risk_free_rate):
        raise ValueError("Invalid annualization or risk-free rate")
    if not strategy_returns.index.is_unique or not benchmark_returns.index.is_unique:
        raise ValueError("Return timestamps must be unique")
    df = pd.concat([strategy_returns.rename("strategy"), benchmark_returns.rename("benchmark")],
                   axis=1, join="inner").replace([np.inf, -np.inf], np.nan).dropna()
    result = dict(alpha=None, beta=None, excess_return=None, tracking_error=None,
                  information_ratio=None, paired_observations=int(len(df)))
    if len(df) < 2:
        return result
    active = df.strategy - df.benchmark
    tracking = float(active.std(ddof=1) * math.sqrt(periods_per_year))
    excess = float(active.mean() * periods_per_year)
    variance = float(df.benchmark.var(ddof=1))
    result.update(excess_return=excess, tracking_error=tracking,
                  information_ratio=excess/tracking if tracking > 0 else None)
    if variance > 0:
        beta = float(df.strategy.cov(df.benchmark) / variance)
        rf = risk_free_rate / periods_per_year
        alpha = float(((df.strategy.mean() - rf) - beta * (df.benchmark.mean() - rf)) * periods_per_year)
        result.update(beta=beta, alpha=alpha)
    return result


def deflated_sharpe_ratio(estimated_sharpe: float, sharpe_std: float | None,
                          num_experiments: int, num_samples: int,
                          *, skewness: float = 0., kurtosis: float = 3.,
                          periods_per_year: float = 1., null_sharpe: float = 0.) -> float | None:
    """One-sided p-value (1-DSR confidence) under iid returns and trial normality.

    Sharpe and across-trial Sharpe SD must use the SAME annualization;
    skewness and Pearson kurtosis describe *period returns*. Supply a defensible
    effective independent trial count, or conservatively the actual trial count.
    A single trial uses a probabilistic Sharpe test with null_sharpe, not p=0.
    """
    if num_experiments < 1 or num_samples < 3 or periods_per_year <= 0:
        return None
    if not all(math.isfinite(x) for x in (estimated_sharpe, skewness, kurtosis,
                                          periods_per_year, null_sharpe)):
        return None
    if kurtosis < 1:
        return None
    scale = math.sqrt(periods_per_year)
    observed = estimated_sharpe / scale
    hurdle = null_sharpe / scale
    normal = NormalDist()
    if num_experiments > 1:
        if sharpe_std is None or not math.isfinite(sharpe_std) or sharpe_std <= 0:
            return None
        gamma = 0.5772156649015329
        expected_max = ((1-gamma) * normal.inv_cdf(1-1/num_experiments) +
                        gamma * normal.inv_cdf(1-1/(num_experiments*math.e)))
        hurdle += (sharpe_std/scale) * expected_max
    variance = 1 - skewness * observed + ((kurtosis - 1) / 4) * observed**2
    if variance <= 0:
        return None
    z = (observed - hurdle) * math.sqrt(num_samples - 1) / math.sqrt(variance)
    # erfc avoids catastrophic cancellation in the small-p tail.
    return .5 * math.erfc(z / math.sqrt(2))


def purged_walk_forward_folds(n_samples: int, n_splits: int = 5, purge_bars: int = 5,
                              embargo_bars: int = 10, *, min_train_size: int | None = None,
                              label_end_indices: Sequence[int] | None = None
                              ) -> Iterator[tuple[list[int], list[int]]]:
    """Expanding chronological CV, no future/post-test training per fold.

    Embargo inserts unused observations after each validation fold. Purge bars
    and optional true label-end indices remove any training label touching test.
    For a multi-asset panel, call with unique timestamp count; never split rows
    by position when multiple assets share one timestamp.
    """
    if n_samples < 2 or n_splits < 1 or min(purge_bars, embargo_bars) < 0:
        raise ValueError("Invalid fold settings")
    min_train = min_train_size if min_train_size is not None else max(1, n_samples // (n_splits + 1))
    if min_train < 1:
        raise ValueError("Invalid minimum training size")
    if label_end_indices is not None and (len(label_end_indices) != n_samples or
                                         any(end < i for i, end in enumerate(label_end_indices))):
        raise ValueError("Invalid label end indices")
    first = min_train + purge_bars
    available = n_samples - first - (n_splits - 1) * embargo_bars
    if available < n_splits:
        raise ValueError("Not enough samples for requested nonempty folds")
    fold_size, remainder = divmod(available, n_splits)
    test_start = first
    for fold in range(n_splits):
        test_end = test_start + fold_size + (fold < remainder)
        train = [i for i in range(test_start - purge_bars)
                 if label_end_indices is None or label_end_indices[i] < test_start]
        if len(train) < min_train:
            raise ValueError("Insufficient training history after true label purge")
        yield train, list(range(test_start, test_end))
        test_start = test_end + embargo_bars


def assert_no_data_leakage(strategy_func: Callable, df: pd.DataFrame) -> bool:
    """Check prefix invariance versus truncated and future-mutated OHLCV data.

    This is a regression test, not proof that arbitrary features/data are causal.
    Labels must not be included in the returned strategy features.
    """
    if len(df) < 10:
        raise ValueError("Need at least ten rows to test leakage")
    baseline = strategy_func(df.copy(deep=True))
    if not isinstance(baseline, (pd.Series, pd.DataFrame)) or len(baseline) != len(df):
        raise ValueError("Strategy must return index-aligned Series/DataFrame")
    for frac in (.5, .8):
        cutoff = int(len(df)*frac)
        past = strategy_func(df.iloc[:cutoff].copy(deep=True))
        changed = df.copy(deep=True)
        for col in changed.columns:
            if str(col).lower() in {"open", "high", "low", "close", "volume"}:
                changed[col] = changed[col].astype(float)
                changed.iloc[cutoff:, changed.columns.get_loc(col)] *= 3.
        actual = strategy_func(changed)
        check = pd.testing.assert_series_equal if isinstance(baseline, pd.Series) else pd.testing.assert_frame_equal
        try:
            check(baseline.iloc[:cutoff], past, check_exact=False, rtol=1e-10, atol=1e-12)
            check(baseline.iloc[:cutoff], actual.iloc[:cutoff], check_exact=False, rtol=1e-10, atol=1e-12)
        except AssertionError as error:
            raise AssertionError("DATA LEAKAGE: strategy prefix changed when future data changed or was removed") from error
    return True


# Backward-compatible name from the proposed API; don't auto-collect as a pytest test.
test_no_data_leakage = assert_no_data_leakage
test_no_data_leakage.__test__ = False
