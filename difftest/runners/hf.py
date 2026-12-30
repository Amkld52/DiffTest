"""Hugging Face Transformers runner (the reference stack)."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from difftest.runners.base import BaseRunner, GenerationResult

_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


class HFRunner(BaseRunner):
    name = "hf"

    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.device = "cpu"

    def load(self, model_id: str, precision: str = "fp16",
             device: str | None = None, revision: str | None = None,
             **options: Any) -> None:
        """revision: a Hub commit hash or branch, to pin exact model files."""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # int8/int4 use the bitsandbytes library, which only runs on an NVIDIA
        # GPU (CUDA). Check this first so the user gets a clear message instead
        # of a confusing error from deep inside bitsandbytes or transformers.
        on_gpu = torch.cuda.is_available() and self.device.startswith("cuda")
        if precision in ("int8", "int4") and not on_gpu:
            raise RuntimeError(
                f"precision '{precision}' needs a CUDA GPU (bitsandbytes), "
                f"but none is available (device='{self.device}'). "
                "Use fp32, fp16 or bf16 on CPU instead."
            )
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        if precision in ("int8", "int4"):
            from transformers import BitsAndBytesConfig
            cfg = BitsAndBytesConfig(
                load_in_8bit=(precision == "int8"),
                load_in_4bit=(precision == "int4"),
                bnb_4bit_compute_dtype=torch.float16,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=revision, quantization_config=cfg,
                device_map={"": 0},
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=revision, torch_dtype=_DTYPES[precision]
            ).to(self.device)
        self.model.eval()

    def _encode(self, prompt: str):
        """Prompt -> model inputs. An empty prompt has no token to predict
        from; say so instead of failing deep inside the model."""
        inputs = self.tokenizer(prompt, return_tensors="pt")
        if inputs["input_ids"].shape[1] == 0:
            raise ValueError("empty prompt: there is no token to predict from")
        return inputs.to(self.device)

    def generate(self, prompts: list[str],
                 max_new_tokens: int = 32) -> list[GenerationResult]:
        # Stop tokens (Qwen has two). Like the other runners, we stop at one
        # but do not include it in token_ids.
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        results = []
        for prompt in prompts:  # one at a time, so batching never changes results
            inputs = self._encode(prompt)
            with torch.no_grad():
                # repetition_penalty=1.0: the model's generation_config.json can
                # set a penalty (Qwen uses 1.1) that applies even without
                # sampling. Turning it off gives plain greedy decoding, the
                # same as llama.cpp and ONNX Runtime do.
                out = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                    repetition_penalty=1.0,
                )
            new_ids = out[0][inputs["input_ids"].shape[1]:].tolist()
            if new_ids and new_ids[-1] in eos_ids:
                new_ids = new_ids[:-1]
            text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            results.append(GenerationResult(prompt=prompt, text=text, token_ids=new_ids))
        return results

    def get_logits(self, prompt: str) -> np.ndarray:
        inputs = self._encode(prompt)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1, :]
        return logits.float().cpu().numpy()

    def get_activations(self, prompt: str,
                        layers: list[int] | None = None) -> dict[int, np.ndarray]:
        inputs = self._encode(prompt)
        with torch.no_grad():
            hidden = self.model(**inputs, output_hidden_states=True).hidden_states
        wanted = range(len(hidden)) if layers is None else layers
        return {i: hidden[i][0, -1, :].float().cpu().numpy() for i in wanted}
