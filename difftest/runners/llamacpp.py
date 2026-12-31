"""llama.cpp runner (GGUF models), following the same interface as HFRunner."""
from __future__ import annotations

from typing import Any

import numpy as np
from llama_cpp import Llama

from difftest.runners.base import BaseRunner, GenerationResult


class LlamaCppRunner(BaseRunner):
    name = "llamacpp"

    def __init__(self) -> None:
        self.llm: Llama | None = None

    def load(self, model_id: str, n_ctx: int = 2048,
             n_gpu_layers: int = 0, **options: Any) -> None:
        """model_id is the path to a .gguf file."""
        self.llm = Llama(model_path=model_id, n_ctx=n_ctx,
                         n_gpu_layers=n_gpu_layers, logits_all=True, verbose=False)

    def _tokens(self, prompt: str) -> list[int]:
        # add_bos=False to match the Hugging Face tokenizer for Qwen
        return self.llm.tokenize(prompt.encode("utf-8"), add_bos=False)

    def _last_logits(self) -> np.ndarray:
        return np.array(self.llm.scores[self.llm.n_tokens - 1, :], dtype=np.float32)

    def generate(self, prompts: list[str],
                 max_new_tokens: int = 32) -> list[GenerationResult]:
        results = []
        for prompt in prompts:
            self.llm.reset()
            self.llm.eval(self._tokens(prompt))
            new_ids: list[int] = []
            for _ in range(max_new_tokens):
                next_id = int(np.argmax(self._last_logits()))  # greedy
                if next_id == self.llm.token_eos():
                    break
                new_ids.append(next_id)
                self.llm.eval([next_id])
            text = self.llm.detokenize(new_ids).decode("utf-8", errors="ignore")
            results.append(GenerationResult(prompt=prompt, text=text, token_ids=new_ids))
        return results

    def get_logits(self, prompt: str) -> np.ndarray:
        self.llm.reset()
        self.llm.eval(self._tokens(prompt))
        return self._last_logits()
