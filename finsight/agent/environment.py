"""The execution environment: state + sandbox + tools.

The agent (the LLM) only ever *decides* what code to run. This Environment is
what actually runs it, holds the session state (tables, artifacts, workspace
variables), and exposes the tool functions the generated code may call.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from ..tools import core, finance
from .sandbox import Sandbox, SandboxViolation


@dataclass
class Artifact:
    """Something the agent produced worth keeping: a table, chart spec, or stat."""
    id: str
    kind: str            # "table" | "chart" | "stats"
    title: str
    payload: Any


class Environment:
    """Owns session state and executes generated code safely."""

    def __init__(self, tables: dict[str, pd.DataFrame]) -> None:
        # Named tables the agent starts with, e.g. {"prices": df, "sectors": df}.
        self.tables: dict[str, pd.DataFrame] = dict(tables)
        self.artifacts: dict[str, Artifact] = {}
        self.workspace: dict[str, Any] = {}   # scratch variables across steps
        self.active_table: str | None = next(iter(self.tables), None)
        self._sandbox = Sandbox()

    # --- artifact helpers ----------------------------------------------------
    def put_artifact(self, kind: str, title: str, payload: Any) -> str:
        art_id = f"{kind}_{uuid.uuid4().hex[:6]}"
        self.artifacts[art_id] = Artifact(art_id, kind, title, payload)
        if kind == "table" and isinstance(payload, pd.DataFrame):
            self.tables[art_id] = payload
        return art_id

    def save_table(self, df: pd.DataFrame, title: str = "result") -> str:
        """Store a DataFrame as a new table artifact and make it active."""
        art_id = self.put_artifact("table", title, df)
        self.active_table = art_id
        return art_id

    # --- introspection for the prompt ---------------------------------------
    def state_summary(self) -> str:
        """Text snapshot of current tables/artifacts for injection into the prompt."""
        lines = ["Tables available:"]
        for name, df in self.tables.items():
            marker = " (active)" if name == self.active_table else ""
            cols = ", ".join(df.columns)
            lines.append(f"  - {name}{marker}: {len(df)} rows [{cols}]")
        if self.artifacts:
            charts = [a for a in self.artifacts.values() if a.kind == "chart"]
            if charts:
                lines.append("Charts produced: " + ", ".join(a.title for a in charts))
        return "\n".join(lines)

    # --- the namespace generated code runs against ---------------------------
    def _build_namespace(self) -> dict[str, Any]:
        env = self

        def get_table(name: str) -> pd.DataFrame:
            if name not in env.tables:
                raise KeyError(f"Unknown table '{name}'. Available: {list(env.tables)}")
            return env.tables[name]

        def save_table(df: pd.DataFrame, title: str = "result") -> str:
            return env.save_table(df, title)

        def publish_table(df: pd.DataFrame, title: str = "table") -> str:
            return env.put_artifact("table", title, df)

        def publish_chart(spec: dict, title: str = "chart") -> str:
            return env.put_artifact("chart", title, spec)

        def publish_stats(values: dict, title: str = "stats") -> str:
            return env.put_artifact("stats", title, values)

        # Registry of callables the model may use inside its code.
        ns: dict[str, Callable] = {
            # state access
            "get_table": get_table,
            "save_table": save_table,
            "publish_table": publish_table,
            "publish_chart": publish_chart,
            "publish_stats": publish_stats,
            "tables": env.tables,
            # core tools
            "schema": core.schema,
            "preview": core.preview,
            "filter_rows": core.filter_rows,
            "sort_rows": core.sort_rows,
            "group_by": core.group_by,
            "join": core.join,
            "compute_stats": core.compute_stats,
            # finance tools
            "daily_returns": finance.daily_returns,
            "moving_average": finance.moving_average,
            "volatility": finance.volatility,
            "max_drawdown": finance.max_drawdown,
            "sharpe_ratio": finance.sharpe_ratio,
            "correlation": finance.correlation,
            "compare_normalized": finance.compare_normalized,
        }
        # Carry over user-created variables from previous steps so code can
        # compose across turns (e.g. define `prices` in one step, use it next).
        ns.update(env.workspace)
        # Pre-load the initial named tables (e.g. `prices`, `sectors`) as bare
        # variables so generated code can reference them directly without a
        # get_table() call. Workspace vars take precedence if the agent
        # reassigned a name. Only valid Python identifiers are injected.
        for name, df in env.tables.items():
            if name.isidentifier() and name not in env.workspace:
                ns[name] = df
        return ns

    def execute(self, code: str) -> dict[str, Any]:
        """Run generated code, capturing stdout and any ``result`` variable.

        Returns {"success", "output", "result"} where ``result`` is whatever the
        code assigned to a variable named ``result`` (our convention for handing
        a value back to the agent), and ``output`` is captured print text.
        """
        import contextlib
        import io

        ns = self._build_namespace()
        tool_names = set(ns)  # names we injected; don't persist these
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                after = self._sandbox.run(code, ns)
            # Persist any NEW user variables (not our tools, not dunders) so the
            # next step can reference them -- this is what lets code compose
            # across steps instead of hitting NameError each turn.
            for name, value in after.items():
                if name in tool_names or name.startswith("__") or name in ("pd", "np"):
                    continue
                self.workspace[name] = value
            result = after.get("result", None)
            return {"success": True, "output": buf.getvalue(), "result": result}
        except SandboxViolation as exc:
            return {"success": False, "output": f"SandboxViolation: {exc}", "result": None}
        except Exception as exc:  # noqa: BLE001 - surface any runtime error to the agent
            import traceback
            tb = traceback.format_exc(limit=2)
            return {"success": False, "output": f"{type(exc).__name__}: {exc}\n{tb}", "result": None}
