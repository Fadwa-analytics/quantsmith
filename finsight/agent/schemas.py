"""Structured outputs the LLM must return (Pydantic models).

Using structured outputs (Workshop 2) constrains the model to emit exactly the
fields we need, so parsing never depends on fragile string handling.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class CodeStep(BaseModel):
    """One reasoning+action step from the agent.

    plan : short human-readable description of what this step will do.
    code : Python to execute in the sandbox. May be empty when `done` is True.
    done : True when the agent believes it has enough to answer the user.
    answer : the user-facing natural-language answer (filled when `done`).
    """

    plan: str = Field(description="What this step does, in one or two sentences.")
    code: str = Field(default="", description="Python code to run this step. Empty if done.")
    done: bool = Field(default=False, description="True when ready to give the final answer.")
    answer: str = Field(default="", description="Final user-facing answer when done=True.")


class ReviewResult(BaseModel):
    """Verdict from the review pass (the outer-loop robustness check)."""

    approved: bool = Field(description="True if the answer is correct and grounded.")
    feedback: str = Field(default="", description="What to fix, if not approved.")
