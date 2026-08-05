"""Finance-specific analytics tools -- the domain differentiator.

None of these quantities exist as raw columns in the price data; they are derived
(the finance equivalent of the workshop's made-up "bulkiness" metric). Exposing
them as first-class tools -- and letting the coding agent compose them -- is what
takes this beyond the in-class agent.

Conventions
-----------
* All functions operate on a *single ticker's* price history unless noted, sorted
  ascending by Date, and use the (already split/dividend-adjusted) ``Close``.
* ``TRADING_DAYS = 252`` is the standard count of trading days per year, used to
  annualize volatility and the Sharpe ratio.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .core import ToolResult

TRADING_DAYS = 252


def _one_ticker(df: pd.DataFrame, ticker: str | None) -> tuple[pd.DataFrame | None, str | None]:
    """Return a single ticker's rows sorted by Date, or an error message."""
    if "Ticker" in df.columns and df["Ticker"].nunique() > 1:
        if ticker is None:
            return None, "Multiple tickers present; specify `ticker`."
        df = df[df["Ticker"] == ticker]
    if df.empty:
        return None, f"No rows for ticker {ticker!r}."
    if "Close" not in df.columns:
        return None, "A 'Close' column is required."
    return df.sort_values("Date").reset_index(drop=True), None


def daily_returns(df: pd.DataFrame, ticker: str | None = None) -> ToolResult:
    """Add daily and cumulative percentage returns from Close."""
    sub, err = _one_ticker(df, ticker)
    if err:
        return ToolResult(False, err)
    out = sub.copy()
    out["DailyReturn"] = out["Close"].pct_change()
    out["CumReturn"] = (1 + out["DailyReturn"]).cumprod() - 1
    total = out["CumReturn"].iloc[-1]
    return ToolResult(
        True,
        f"{ticker or 'series'}: cumulative return over period = {total:.2%}.",
        out,
        meta={"cumulative_return": float(total)},
    )


def moving_average(df: pd.DataFrame, window: int, ticker: str | None = None,
                   kind: str = "SMA") -> ToolResult:
    """Add a simple (SMA) or exponential (EMA) moving average of Close."""
    sub, err = _one_ticker(df, ticker)
    if err:
        return ToolResult(False, err)
    out = sub.copy()
    col = f"{kind}{window}"
    if kind.upper() == "EMA":
        out[col] = out["Close"].ewm(span=window, adjust=False).mean()
    else:
        out[col] = out["Close"].rolling(window).mean()
    return ToolResult(True, f"Added {col} for {ticker or 'series'}.", out, meta={"column": col})


def volatility(df: pd.DataFrame, ticker: str | None = None, window: int | None = None,
               annualized: bool = True) -> ToolResult:
    """Volatility = std of daily returns, optionally rolling and annualized."""
    sub, err = _one_ticker(df, ticker)
    if err:
        return ToolResult(False, err)
    rets = sub["Close"].pct_change().dropna()
    factor = np.sqrt(TRADING_DAYS) if annualized else 1.0
    if window:
        out = sub.copy()
        out["Volatility"] = sub["Close"].pct_change().rolling(window).std() * factor
        latest = out["Volatility"].iloc[-1]
        return ToolResult(True, f"{ticker or 'series'}: latest {window}d "
                          f"{'annualized ' if annualized else ''}volatility = {latest:.2%}.",
                          out, meta={"latest_volatility": float(latest)})
    vol = float(rets.std() * factor)
    return ToolResult(True, f"{ticker or 'series'}: "
                      f"{'annualized ' if annualized else ''}volatility = {vol:.2%}.",
                      vol, meta={"volatility": vol})


def max_drawdown(df: pd.DataFrame, ticker: str | None = None) -> ToolResult:
    """Largest peak-to-trough decline in Close over the period."""
    sub, err = _one_ticker(df, ticker)
    if err:
        return ToolResult(False, err)
    close = sub["Close"]
    running_max = close.cummax()
    drawdown = close / running_max - 1
    mdd = float(drawdown.min())
    trough_i = int(drawdown.idxmin())
    trough_date = sub.loc[trough_i, "Date"]
    return ToolResult(True, f"{ticker or 'series'}: max drawdown = {mdd:.2%} "
                      f"(trough {pd.Timestamp(trough_date).date()}).",
                      mdd, meta={"max_drawdown": mdd, "trough_date": str(pd.Timestamp(trough_date).date())})


def sharpe_ratio(df: pd.DataFrame, ticker: str | None = None,
                 risk_free_rate: float = 0.0) -> ToolResult:
    """Annualized Sharpe ratio from daily returns.

    ``risk_free_rate`` is an annual rate (e.g. 0.04 for 4%).
    """
    sub, err = _one_ticker(df, ticker)
    if err:
        return ToolResult(False, err)
    rets = sub["Close"].pct_change().dropna()
    rf_daily = risk_free_rate / TRADING_DAYS
    excess = rets - rf_daily
    if excess.std() == 0:
        return ToolResult(False, "Zero variance; Sharpe undefined.")
    sharpe = float(np.sqrt(TRADING_DAYS) * excess.mean() / excess.std())
    return ToolResult(True, f"{ticker or 'series'}: Sharpe ratio = {sharpe:.2f} "
                      f"(rf={risk_free_rate:.1%}).", sharpe, meta={"sharpe": sharpe})


def correlation(df: pd.DataFrame, ticker_a: str, ticker_b: str) -> ToolResult:
    """Correlation between two tickers' daily returns.

    Expects a multi-ticker table containing both symbols.
    """
    if "Ticker" not in df.columns:
        return ToolResult(False, "Need a multi-ticker table with a 'Ticker' column.")
    wide = (df[df["Ticker"].isin([ticker_a, ticker_b])]
            .pivot_table(index="Date", columns="Ticker", values="Close"))
    if ticker_a not in wide.columns or ticker_b not in wide.columns:
        return ToolResult(False, f"Both {ticker_a} and {ticker_b} must be present.")
    corr = float(wide[ticker_a].pct_change().corr(wide[ticker_b].pct_change()))
    return ToolResult(True, f"Return correlation {ticker_a}-{ticker_b} = {corr:.2f}.",
                      corr, meta={"correlation": corr})


def compare_normalized(df: pd.DataFrame, tickers: list[str], base: float = 100.0) -> ToolResult:
    """Rebase multiple tickers to a common start value for fair growth comparison.

    Returns a wide table (index=Date, one column per ticker) where each series
    starts at ``base``. Ideal for a multi-line growth chart.
    """
    if "Ticker" not in df.columns:
        return ToolResult(False, "Need a multi-ticker table with a 'Ticker' column.")
    sub = df[df["Ticker"].isin(tickers)]
    wide = sub.pivot_table(index="Date", columns="Ticker", values="Close").dropna()
    if wide.empty:
        return ToolResult(False, f"No overlapping dates for {tickers}.")
    normalized = wide / wide.iloc[0] * base
    finals = {t: float(normalized[t].iloc[-1]) for t in normalized.columns}
    best = max(finals, key=finals.get)
    summary = "Rebased to {:.0f}. Final: ".format(base) + ", ".join(
        f"{t}={v:.0f}" for t, v in finals.items()) + f". Best: {best}."
    return ToolResult(True, summary, normalized.reset_index(), meta={"finals": finals})
