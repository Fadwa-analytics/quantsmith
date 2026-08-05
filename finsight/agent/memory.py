"""Conversational memory.

Keeps the running user/assistant turns and compiles them into prompt text.
Implements the Workshop 6 scaling strategy: keep the last K turns verbatim and,
once history grows past that, fold older turns into an LLM-written running
summary so the prompt stays bounded.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Turn:
    role: str            # "user" | "assistant"
    content: str
    artifacts: list[str] = field(default_factory=list)


class Memory:
    """Stores turns and renders them as prompt context."""

    def __init__(self, keep_last: int = 8) -> None:
        self.turns: list[Turn] = []
        self.summary: str = ""
        self.keep_last = keep_last

    def record_user(self, content: str) -> None:
        self.turns.append(Turn("user", content))

    def record_assistant(self, content: str, artifacts: list[str] | None = None) -> None:
        self.turns.append(Turn("assistant", content, artifacts or []))

    def render(self) -> str:
        """Return conversation context: running summary + recent verbatim turns."""
        parts: list[str] = []
        if self.summary:
            parts.append(f"Summary of earlier conversation:\n{self.summary}")
        recent = self.turns[-self.keep_last:]
        if recent:
            parts.append("Recent turns:")
            for t in recent:
                extra = f" [artifacts: {', '.join(t.artifacts)}]" if t.artifacts else ""
                parts.append(f"  {t.role}: {t.content}{extra}")
        return "\n".join(parts) if parts else "(no prior conversation)"

    def maybe_summarize(self, llm) -> None:
        """Fold older turns into the running summary once history is long.

        Called opportunistically; safe to skip if no LLM is available.
        """
        if len(self.turns) <= self.keep_last or llm is None:
            return
        older = self.turns[: -self.keep_last]
        older_text = "\n".join(f"{t.role}: {t.content}" for t in older)
        from .schemas import CodeStep  # reuse a simple text field carrier

        prompt = (
            "You are compressing older conversation history into a concise running "
            "summary. Preserve which tables/artifacts were created and key findings. "
            f"Existing summary:\n{self.summary}\n\nTurns to fold in:\n{older_text}"
        )
        try:
            # Reuse the structured endpoint minimally: ask for a summary in `plan`.
            result = llm.parse(
                system="Summaries only. Put the summary in the `plan` field; leave others empty.",
                user=prompt,
                schema=CodeStep,
            )
            self.summary = result.plan
            self.turns = self.turns[-self.keep_last:]
        except Exception:  # noqa: BLE001 - summarization is best-effort
            pass
