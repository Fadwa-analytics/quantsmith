"""Data loading for the FinSight agent.

The raw Kaggle files ("S&P 500 Stocks - Daily Historical Data (10 Years)") are one
CSV per ticker with an unusual THREE-row header produced by a pandas/yfinance
multi-index export:

    Price,Close,High,Low,Open,Volume      <- row 0 (field group)
    Ticker,XOM,XOM,XOM,XOM,XOM            <- row 1 (repeated ticker)
    Date,,,,,                             <- row 2 (index label)
    2015-12-21,49.85,50.39,49.46,50.19,14460500   <- data starts here

So the real columns, in file order, are: Date, Close, High, Low, Open, Volume.
This module strips that header, adds a `Ticker` column derived from the filename,
reorders to conventional OHLCV, and stacks every ticker into a single tidy
DataFrame (one row per ticker-day) -- the shape every tool expects.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

# Column order as it appears in the raw files (after the 3-row header).
_RAW_COLUMNS = ["Date", "Close", "High", "Low", "Open", "Volume"]
# The tidy order we expose to the agent.
_TIDY_COLUMNS = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]


def load_ticker(path: str | Path) -> pd.DataFrame:
    """Load a single per-ticker CSV into a tidy DataFrame.

    The ticker symbol is taken from the file name (e.g. ``XOM.csv`` -> ``XOM``).
    """
    path = Path(path)
    ticker = path.stem.upper()
    df = pd.read_csv(
        path,
        skiprows=3,               # drop the 3-row multi-index header
        names=_RAW_COLUMNS,       # supply the real column names
        parse_dates=["Date"],
    )
    df.insert(1, "Ticker", ticker)
    df = df[_TIDY_COLUMNS]
    # Volume can arrive as float if any rows are blank; coerce back to int safely.
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").astype("Int64")
    return df


def load_prices(prices_dir: str | Path, tickers: list[str] | None = None) -> pd.DataFrame:
    """Load and concatenate every ticker CSV in ``prices_dir``.

    Parameters
    ----------
    prices_dir : path to a folder of per-ticker CSV files.
    tickers    : optional whitelist of ticker symbols to load (case-insensitive).
                 If None, every ``*.csv`` in the folder is loaded.

    Returns a single long-format DataFrame sorted by (Ticker, Date).
    """
    prices_dir = Path(prices_dir)
    if not prices_dir.exists():
        raise FileNotFoundError(f"Prices directory not found: {prices_dir}")

    files = sorted(prices_dir.glob("*.csv"))
    if tickers is not None:
        wanted = {t.upper() for t in tickers}
        files = [f for f in files if f.stem.upper() in wanted]
    if not files:
        raise FileNotFoundError(f"No matching CSV files in {prices_dir}")

    frames = [load_ticker(f) for f in files]
    prices = pd.concat(frames, ignore_index=True)
    prices = prices.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    return prices


def load_sectors(sectors_path: str | Path) -> pd.DataFrame:
    """Load the ticker -> sector mapping table."""
    sectors_path = Path(sectors_path)
    if not sectors_path.exists():
        raise FileNotFoundError(f"Sectors file not found: {sectors_path}")
    return pd.read_csv(sectors_path)


def load_all(data_dir: str | Path, tickers: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Convenience loader returning both tables keyed by name.

    Expects ``data_dir`` to contain a ``prices/`` subfolder and a ``sectors.csv``.
    Returns ``{"prices": <df>, "sectors": <df>}`` -- the initial tables the agent
    is seeded with.
    """
    data_dir = Path(data_dir)
    prices = load_prices(data_dir / "prices", tickers=tickers)
    sectors = load_sectors(data_dir / "sectors.csv")
    return {"prices": prices, "sectors": sectors}
