"""ONNX Runtime runner: export the Hugging Face model to ONNX once, then run it.

ONNX is a standard file format for neural networks. ONNX Runtime is a separate
engine (from Microsoft) that runs those files with its own maths kernels, so it
is a genuinely different inference stack from PyTorch.
This runner uses the CPU and fp32 only.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from difftest.runners.base import BaseRunner, GenerationResult

# Bump this whenever _LastPosition or the export settings in _export change,
# so old exported files are not reused by mistake.
EXPORT_VERSION = 1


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
        self.model_sha: str | None = None  # exact Hub commit the model came from
        self.export_dir: Path | None = None  # folder holding model.onnx

    def load(self, model_id: str, precision: str = "fp32",
             revision: str | None = None, export_dir: str | Path | None = None,
             **options: Any) -> None:
        """model_id is a Hugging Face model. It is exported to ONNX on first use
        and the file is reused after that (default folder: models/onnx/...)."""
        if precision != "fp32":
            raise ValueError(f"OnnxRuntimeRunner supports only fp32, not '{precision}'")
        # A branch name like "main" can point to new files tomorrow. Turn it
        # into the exact commit id and load everything from that commit.
        self.model_sha = self._resolve_sha(model_id, revision)
        # Same tokenizer as HFRunner, so both stacks see identical token ids.
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=self.model_sha)
        self.eos_ids = self._eos_ids(model_id, self.model_sha)
        if export_dir is None:
            # The folder name says exactly what was exported, so a different
            # model commit, export code or torch version gets a fresh export.
            safe_name = (f"{model_id.replace('/', '--')}--{self.model_sha[:12]}"
                         f"--export{EXPORT_VERSION}--torch{torch.__version__}")
            export_dir = Path("models/onnx") / safe_name
        export_dir = Path(export_dir)
        self.export_dir = export_dir
        if not (export_dir / "model.onnx").exists():
            self._export(model_id, self.model_sha, export_dir)
        self.session = ort.InferenceSession(
            str(export_dir / "model.onnx"), providers=["CPUExecutionProvider"]
        )

    @staticmethod
    def _resolve_sha(model_id: str, revision: str | None) -> str:
        """The exact commit id behind a revision ("main", a tag or a commit).
        Downloading one small file gives a path .../snapshots/<commit>/config.json;
        this also works offline when the model is already in the local cache."""
        path = hf_hub_download(model_id, "config.json", revision=revision)
        return Path(path).parent.name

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
        # A small record of what this file was built from, for later checks.
        info = {"model": model_id, "model_sha": revision,
                "export_version": EXPORT_VERSION, "torch": torch.__version__,
                "onnxruntime": ort.__version__}
        (partial / "export_info.json").write_text(json.dumps(info, indent=2))
        partial.rename(export_dir)

    def _run(self, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """One forward pass. Returns last-position logits and hidden states."""
        logits, hidden = self.session.run(
            None, {"input_ids": np.array([ids], dtype=np.int64)}
        )
        return logits[0], hidden[:, 0, :]

    def _tokens(self, prompt: str) -> list[int]:
        ids = self.tokenizer(prompt)["input_ids"]
        if not ids:  # same message as the other runners
            raise ValueError("empty prompt: there is no token to predict from")
        return ids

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
