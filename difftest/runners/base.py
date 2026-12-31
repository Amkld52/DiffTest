"""Shared interface that every inference stack runner must follow."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class GenerationResult:
    """Output of generating text for one prompt."""

    prompt: str
    text: str
    token_ids: list[int]


class BaseRunner(ABC):
    """One subclass per stack (hf.py, llamacpp.py, ...)."""

    name: str = "base"

    @abstractmethod
    def load(self, model_id: str, **options: Any) -> None:
        """Load a model (options: precision, device, and so on)."""

    @abstractmethod
    def generate(
        self, prompts: list[str], max_new_tokens: int = 32
    ) -> list[GenerationResult]:
        """Greedy-decode each prompt and return text plus token ids."""

    @abstractmethod
    def get_logits(self, prompt: str) -> np.ndarray:
        """Return next-token scores over the vocabulary (1-D float array)."""

    def get_activations(
        self, prompt: str, layers: list[int] | None = None
    ) -> dict[int, np.ndarray]:
        """Return per-layer outputs. Optional until layer bisection starts."""
        raise NotImplementedError(f"{self.name} does not expose activations yet")
