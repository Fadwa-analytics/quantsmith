"""LLM interface and an OpenAI implementation.

Thin wrapper around the OpenAI client that returns parsed Pydantic objects via
the structured-outputs API. Kept behind an interface so you could swap in a
different provider without touching the agent loop.
"""

from __future__ import annotations

import os
from typing import Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLM:
    """Interface: parse a prompt into a typed Pydantic object."""

    def parse(self, system: str, user: str, schema: Type[T]) -> T:  # pragma: no cover
        raise NotImplementedError


class OpenAILLM(LLM):
    """OpenAI-backed LLM using the structured-outputs (parse) endpoint.

    Reads the API key from the ``OPENAI_API_KEY`` environment variable (this is
    how the JupyterHub environment provides it). Raises a clear error if missing.
    """

    def __init__(self, model: str = "gpt-4o-2024-08-06", temperature: float = 0.0) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install the OpenAI SDK: pip install openai") from exc

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. In JupyterHub it is provided as an "
                "environment variable; locally, export it before running."
            )
        self._client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature

    def parse(self, system: str, user: str, schema: Type[T]) -> T:
        completion = self._client.beta.chat.completions.parse(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format=schema,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:  # pragma: no cover
            raise RuntimeError("Model returned no parsed output.")
        return parsed
