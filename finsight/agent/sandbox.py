"""A restricted execution environment for LLM-generated code.

Design note (why this differs from the in-class agent)
------------------------------------------------------
The workshop demo whitelisted a very narrow set of builtins and blocked *all*
imports, including pandas and numpy. For a financial-analytics agent that was a
constant source of failures: nearly every derived-metric query (rolling
volatility, returns, moving averages) wants pandas/numpy, so the agent kept
emitting ``import numpy`` and hitting "import not found," then self-healing.

Instead we PRE-INJECT ``pd`` and ``np`` (and the analytics helpers) into the
execution namespace, and we STILL block the genuinely dangerous surface: no
``open``, no ``os``/``sys``/``subprocess``, no network, no ``eval``/``exec``/
``compile``, no ``__import__``. The system prompt tells the model exactly what is
available, which is the real fix for the import churn.

This is defense-in-depth for a *trusted-ish* environment (you run it on your own
data), not a hardened multi-tenant jail. For that you would reach for
RestrictedPython, a container, or a service like E2B -- as discussed in Workshop 6.
"""

from __future__ import annotations

import ast
from typing import Any

import numpy as np
import pandas as pd

# --- Builtins we consider safe to expose to generated code -------------------
_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "format": format, "frozenset": frozenset, "int": int, "isinstance": isinstance,
    "len": len, "list": list, "map": map, "max": max, "min": min, "print": print,
    "range": range, "reversed": reversed, "round": round, "set": set,
    "slice": slice, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
    "zip": zip, "True": True, "False": False, "None": None,
}

# --- AST node types that are forbidden regardless of names -------------------
# We reject imports outright (pd/np are already injected), plus the usual escape
# hatches. Attribute access like ``obj.__globals__`` is caught by name below.
_FORBIDDEN_NODES = (
    ast.Import,
    ast.ImportFrom,
)

# Names/attributes that must never appear in generated code.
_FORBIDDEN_NAMES = {
    "__import__", "eval", "exec", "compile", "open", "input",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
    "os", "sys", "subprocess", "socket", "shutil", "requests", "urllib",
    "pickle", "marshal", "importlib", "builtins",
    "__globals__", "__builtins__", "__subclasses__", "__bases__",
    "__class__", "__mro__", "__dict__", "__code__", "__closure__",
}


class SandboxViolation(Exception):
    """Raised when generated code references a forbidden construct."""


def _static_check(code: str) -> None:
    """Reject code containing forbidden imports, names, or dunder attributes.

    Runs BEFORE execution so a bad snippet never touches the interpreter.
    """
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxViolation(f"Syntax error in generated code: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            raise SandboxViolation(
                "Imports are not allowed. `pd` (pandas) and `np` (numpy) are "
                "already available, along with the provided tool functions."
            )
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            raise SandboxViolation(f"Use of '{node.id}' is not allowed.")
        if isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_NAMES:
            raise SandboxViolation(f"Access to attribute '{node.attr}' is not allowed.")


class Sandbox:
    """Executes generated code against a controlled namespace.

    The namespace always contains ``pd`` and ``np``. Additional names (tool
    functions, the artifact store, table handles) are supplied per-run via
    ``base_namespace``.
    """

    def __init__(self) -> None:
        self._builtins = dict(_SAFE_BUILTINS)

    def run(self, code: str, base_namespace: dict[str, Any]) -> dict[str, Any]:
        """Statically check, then execute ``code``.

        Returns the namespace after execution so the caller can pull out any
        variables the code created (e.g. a ``result`` table).
        """
        _static_check(code)

        namespace: dict[str, Any] = {
            "__builtins__": self._builtins,
            "pd": pd,
            "np": np,
        }
        namespace.update(base_namespace)

        # exec runs the whole snippet; chained tool calls compose naturally here,
        # which is the entire point of a *coding* agent (Workshop 5).
        exec(code, namespace)  # noqa: S102 - intentional, guarded by _static_check
        return namespace
