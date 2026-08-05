"""Core table-manipulation tools (domain-agnostic).

These mirror the primitives from the workshops (schema/preview/filter/sort/
group_by/join/stats) but return a uniform contract so the agent can read a text
summary and reuse the resulting data. Every tool returns a ``ToolResult``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

# Fixed vocabularies -> exposed as enums to the LLM so it can't invent operations.
FilterOp = Literal["==", "!=", ">", ">=", "<", "<=", "in", "not in", "contains"]
Agg = Literal["mean", "sum", "min", "max", "count", "median", "std", "var", "first", "last"]


@dataclass
class ToolResult:
    """Uniform return contract for every tool (Workshop 4).

    success : did the tool run without error
    summary : short natural-language text for the LLM to read
    data    : the payload -- often a DataFrame -- for reuse / publishing
    """

    success: bool
    summary: str
    data: Any = None
    meta: dict = field(default_factory=dict)


def schema(df: pd.DataFrame) -> ToolResult:
    """Describe columns and dtypes of a table."""
    lines = [f"{c} ({df[c].dtype})" for c in df.columns]
    summary = f"{len(df)} rows x {len(df.columns)} cols: " + ", ".join(lines)
    info = pd.DataFrame({"column": df.columns, "dtype": [str(df[c].dtype) for c in df.columns]})
    return ToolResult(True, summary, info)


def preview(df: pd.DataFrame, n: int = 5, mode: Literal["head", "sample"] = "head") -> ToolResult:
    """Return the first ``n`` rows (head) or ``n`` random rows (sample)."""
    n = max(1, min(int(n), len(df)))
    out = df.head(n) if mode == "head" else df.sample(n)
    return ToolResult(True, f"{mode} of {n} rows:\n{out.to_string(index=False)}", out)


def filter_rows(df: pd.DataFrame, column: str, op: FilterOp, value: Any) -> ToolResult:
    """Filter rows by a single condition. Compose by calling repeatedly."""
    if column not in df.columns:
        return ToolResult(False, f"Unknown column '{column}'. Available: {list(df.columns)}")
    s = df[column]
    if op == "==":
        mask = s == value
    elif op == "!=":
        mask = s != value
    elif op == ">":
        mask = s > value
    elif op == ">=":
        mask = s >= value
    elif op == "<":
        mask = s < value
    elif op == "<=":
        mask = s <= value
    elif op == "in":
        mask = s.isin(value if isinstance(value, (list, tuple, set)) else [value])
    elif op == "not in":
        mask = ~s.isin(value if isinstance(value, (list, tuple, set)) else [value])
    elif op == "contains":
        mask = s.astype(str).str.contains(str(value), case=False, na=False)
    else:
        return ToolResult(False, f"Unknown operator '{op}'.")
    out = df[mask]
    return ToolResult(True, f"Filtered {column} {op} {value!r}: {len(out)} of {len(df)} rows remain.", out)


def sort_rows(df: pd.DataFrame, by: str | list[str], ascending: bool = True) -> ToolResult:
    """Sort by one or more columns."""
    cols = [by] if isinstance(by, str) else list(by)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        return ToolResult(False, f"Unknown column(s) {missing}. Available: {list(df.columns)}")
    out = df.sort_values(cols, ascending=ascending)
    return ToolResult(True, f"Sorted by {cols} ({'asc' if ascending else 'desc'}).", out)


def group_by(df: pd.DataFrame, by: str | list[str], column: str, agg: Agg) -> ToolResult:
    """Group by column(s) and aggregate one column."""
    cols = [by] if isinstance(by, str) else list(by)
    missing = [c for c in cols + [column] if c not in df.columns]
    if missing:
        return ToolResult(False, f"Unknown column(s) {missing}. Available: {list(df.columns)}")
    out = df.groupby(cols)[column].agg(agg).reset_index()
    out = out.rename(columns={column: f"{column}_{agg}"})
    return ToolResult(True, f"Grouped by {cols}, {agg} of {column}: {len(out)} groups.", out)


def join(left: pd.DataFrame, right: pd.DataFrame, on: str, how: str = "inner") -> ToolResult:
    """Join two tables on a shared column (e.g. prices + sectors on 'Ticker')."""
    if on not in left.columns or on not in right.columns:
        return ToolResult(False, f"Join key '{on}' must exist in both tables.")
    out = left.merge(right, on=on, how=how)
    return ToolResult(True, f"Joined on '{on}' ({how}): {len(out)} rows, {len(out.columns)} cols.", out)


def compute_stats(df: pd.DataFrame, column: str, aggs: list[Agg] | None = None) -> ToolResult:
    """Compute summary statistics for a numeric column."""
    if column not in df.columns:
        return ToolResult(False, f"Unknown column '{column}'. Available: {list(df.columns)}")
    aggs = aggs or ["count", "mean", "std", "min", "median", "max"]
    values = {a: float(df[column].agg(a)) for a in aggs}
    summary = ", ".join(f"{a}={v:,.4g}" for a, v in values.items())
    return ToolResult(True, f"Stats for {column}: {summary}", values)
