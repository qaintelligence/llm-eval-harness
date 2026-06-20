"""Pluggable model interface for the evaluation harness.

The harness is deliberately offline-first. :class:`MockModel` is fully
deterministic and requires no network access or API keys, so the entire test
suite runs anywhere. :class:`AnthropicModel` is an optional thin adapter over the
official Anthropic SDK for real runs; it is never imported or required by the
tests.
"""

from __future__ import annotations

import abc
import os
from typing import Mapping


class Model(abc.ABC):
    """Abstract base for anything that turns a prompt into a response string."""

    @abc.abstractmethod
    def generate(self, prompt: str) -> str:
        """Return the model's response to ``prompt``."""
        raise NotImplementedError


class MockModel(Model):
    """A deterministic model for offline evaluation.

    Maps known prompts to canned responses. Unknown prompts fall back to
    echoing the prompt (or to a configurable default), which keeps behaviour
    predictable in CI without any external dependency.
    """

    def __init__(
        self,
        responses: Mapping[str, str] | None = None,
        *,
        echo: bool = True,
        default: str | None = None,
    ) -> None:
        self._responses = dict(responses or {})
        self._echo = echo
        self._default = default

    def generate(self, prompt: str) -> str:
        if prompt in self._responses:
            return self._responses[prompt]
        if self._default is not None:
            return self._default
        if self._echo:
            return prompt
        return ""


class AnthropicModel(Model):
    """Optional adapter over the official Anthropic SDK.

    Only used when an API key is available; never required for the test suite.
    Install the optional dependency with ``pip install llm-eval-harness[anthropic]``.

    Example::

        model = AnthropicModel()  # reads ANTHROPIC_API_KEY from the environment
        print(model.generate("What is the capital of France?"))
    """

    def __init__(
        self,
        model: str = "claude-opus-4-8",
        *,
        max_tokens: int = 1024,
        api_key: str | None = None,
        system: str | None = None,
    ) -> None:
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "AnthropicModel requires an API key. Set ANTHROPIC_API_KEY or pass "
                "api_key=. For offline runs use MockModel instead."
            )
        try:
            from anthropic import Anthropic
        except ImportError as exc:  # pragma: no cover - exercised only without extra
            raise RuntimeError(
                "The 'anthropic' package is not installed. Install it with "
                "'pip install llm-eval-harness[anthropic]'."
            ) from exc

        self._client = Anthropic(api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens
        self._system = system

    def generate(self, prompt: str) -> str:
        kwargs = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self._system is not None:
            kwargs["system"] = self._system
        response = self._client.messages.create(**kwargs)
        return "".join(
            block.text for block in response.content if block.type == "text"
        )
