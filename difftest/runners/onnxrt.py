"""ONNX Runtime runner: export the Hugging Face model to ONNX once, then run it.

ONNX is a standard file format for neural networks. ONNX Runtime is a separate
engine (from Microsoft) that runs those files with its own maths kernels, so it
is a genuinely different inference stack from PyTorch.
This runner uses the CPU and fp32 only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from difftest.runners.base import BaseRunner, GenerationResult


class _LastPosition(torch.nn.Module):
    """Wraps the HF model so the exported graph returns only what we need:
    next-token logits and every layer's output, both at the last position."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(input_ids=input_ids, output_hidden_states=True,
                         use_cache=False)
        logits = out.logits[:, -1, :]                          # [batch, vocab]
        hidden = torch.stack(out.hidden_states)[:, :, -1, :]  # [layers+1, batch, hidden]
        return logits, hidden


class OnnxRuntimeRunner(BaseRunner):
    name = "onnxruntime"

    def __init__(self) -> None:
        self.session: ort.InferenceSession | None = None
        self.tokenizer = None
        self.eos_ids: set[int] = set()

    def load(self, model_id: str, precision: str = "fp32",
             revision: str | None = None, export_dir: str | Path | None = None,
             **options: Any) -> None:
        """model_id is a Hugging Face model. It is exported to ONNX on first use
        and the file is reused after that (default folder: models/onnx/...)."""
        if precision != "fp32":
            raise ValueError(f"OnnxRuntimeRunner supports only fp32, not '{precision}'")
        # Same tokenizer as HFRunner, so both stacks see identical token ids.
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.eos_ids = self._eos_ids(model_id, revision)
        if export_dir is None:
            safe_name = model_id.replace("/", "--") + "--" + (revision or "main")
            export_dir = Path("models/onnx") / safe_name
        export_dir = Path(export_dir)
        if not (export_dir / "model.onnx").exists():
            self._export(model_id, revision, export_dir)
        self.session = ort.InferenceSession(
            str(export_dir / "model.onnx"), providers=["CPUExecutionProvider"]
        )

    def _eos_ids(self, model_id: str, revision: str | None) -> set[int]:
        """The token ids that mean "stop" (Qwen has two)."""
        try:
            eos = GenerationConfig.from_pretrained(model_id, revision=revision).eos_token_id
        except OSError:  # the model has no generation_config.json
            eos = self.tokenizer.eos_token_id
        if eos is None:
            return set()
        return set(eos) if isinstance(eos, list) else {eos}

    def _export(self, model_id: str, revision: str | None, export_dir: Path) -> None:
        """Convert the PyTorch model to an ONNX file (slow, done only once)."""
        model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=torch.float32
        ).eval()
        # Any example input works; it only shows the exporter the input's shape.
        example = self.tokenizer("Hello, this is an example.", return_tensors="pt")
        # Write into a temporary folder first and rename it at the end, so a
        # crash halfway never leaves a broken model.onnx that gets reused later.
        partial = export_dir.with_name(export_dir.name + ".partial")
        partial.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            _LastPosition(model).eval(), (example["input_ids"],),
            str(partial / "model.onnx"),
            input_names=["input_ids"], output_names=["logits", "hidden"],
            # Prompt length (dimension 1) may differ on every call.
            dynamic_shapes={"input_ids": {1: torch.export.Dim("seq")}},
            dynamo=True,
        )
        partial.rename(export_dir)

    def _run(self, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """One forward pass. Returns last-position logits and hidden states."""
        logits, hidden = self.session.run(
            None, {"input_ids": np.array([ids], dtype=np.int64)}
        )
        return logits[0], hidden[:, 0, :]

    def _tokens(self, prompt: str) -> list[int]:
        return self.tokenizer(prompt)["input_ids"]

    def generate(self, prompts: list[str],
                 max_new_tokens: int = 32) -> list[GenerationResult]:
        results = []
        for prompt in prompts:
            ids = self._tokens(prompt)
            new_ids: list[int] = []
            for _ in range(max_new_tokens):
                # No KV cache: the whole sequence is re-run every step.
                # Slower, but simple, and fine for a few dozen tokens.
                logits, _ = self._run(ids + new_ids)
                next_id = int(np.argmax(logits))  # greedy
                if next_id in self.eos_ids:  # stop, without keeping the stop token
                    break
                new_ids.append(next_id)
            text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            results.append(GenerationResult(prompt=prompt, text=text, token_ids=new_ids))
        return results

    def get_logits(self, prompt: str) -> np.ndarray:
        return self._run(self._tokens(prompt))[0]

    def get_activations(self, prompt: str,
                        layers: list[int] | None = None) -> dict[int, np.ndarray]:
        hidden = self._run(self._tokens(prompt))[1]
        wanted = range(len(hidden)) if layers is None else layers
        return {i: hidden[i] for i in wanted}
