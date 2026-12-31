"""llama.cpp runner (GGUF models), following the same interface as HFRunner."""
from __future__ import annotations

import ctypes
import os
from typing import Any

import llama_cpp
import numpy as np
from llama_cpp import Llama

from difftest.runners.base import BaseRunner, GenerationResult

_ggml = None  # the ggml C library, loaded the first time activations are asked for


def _ggml_lib() -> ctypes.CDLL:
    """Load libggml-base (shipped inside llama-cpp-python) and describe the C
    functions we call, so ctypes passes and returns the right types."""
    global _ggml
    if _ggml is None:
        libdir = os.path.join(os.path.dirname(llama_cpp.__file__), "lib")
        lib = ctypes.CDLL(os.path.join(libdir, "libggml-base.so"))
        lib.ggml_get_name.restype = ctypes.c_char_p
        lib.ggml_get_name.argtypes = [ctypes.c_void_p]
        lib.ggml_nelements.restype = ctypes.c_int64
        lib.ggml_nelements.argtypes = [ctypes.c_void_p]
        lib.ggml_nbytes.restype = ctypes.c_size_t
        lib.ggml_nbytes.argtypes = [ctypes.c_void_p]
        # Copies a tensor's numbers into our buffer (works for CPU or GPU memory).
        lib.ggml_backend_tensor_get.restype = None
        lib.ggml_backend_tensor_get.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                                ctypes.c_size_t, ctypes.c_size_t]
        _ggml = lib
    return _ggml


class LlamaCppRunner(BaseRunner):
    name = "llamacpp"

    def __init__(self) -> None:
        self.llm: Llama | None = None

    def load(self, model_id: str, n_ctx: int = 2048,
             n_gpu_layers: int = 0, **options: Any) -> None:
        """model_id is the path to a .gguf file. n_gpu_layers=-1 puts every
        layer on the GPU; that needs a llama-cpp-python built with CUDA."""
        # A CPU-only build silently ignores n_gpu_layers, so a "GPU" result
        # would really come from the CPU. Refuse instead.
        if n_gpu_layers != 0 and not llama_cpp.llama_supports_gpu_offload():
            raise RuntimeError(
                "n_gpu_layers was set, but this llama-cpp-python build has no GPU "
                "support. Reinstall it with CMAKE_ARGS=\"-DGGML_CUDA=on\".")
        self.llm = Llama(model_path=model_id, n_ctx=n_ctx,
                         n_gpu_layers=n_gpu_layers, logits_all=True, verbose=False)

    def _tokens(self, prompt: str) -> list[int]:
        # add_bos=False to match the Hugging Face tokenizer for Qwen
        ids = self.llm.tokenize(prompt.encode("utf-8"), add_bos=False)
        # Without this check llama.cpp returns a meaningless row of scores
        # for an empty prompt. (_check_room covers prompts that are too long:
        # generate and get_logits call it; get_activations does not need it,
        # because it makes a context exactly as long as the prompt.)
        if not ids:
            raise ValueError("empty prompt: there is no token to predict from")
        return ids

    def _check_room(self, n_tokens: int) -> None:
        """Clear error when the tokens will not fit in the context window."""
        if n_tokens > self.llm.n_ctx():
            raise ValueError(f"{n_tokens} tokens do not fit in the context size "
                             f"n_ctx={self.llm.n_ctx()}; load with a larger n_ctx")

    def _last_logits(self) -> np.ndarray:
        return np.array(self.llm.scores[self.llm.n_tokens - 1, :], dtype=np.float32)

    def generate(self, prompts: list[str],
                 max_new_tokens: int = 32) -> list[GenerationResult]:
        # "End of generation" covers every stop token the model has (Qwen has
        # two), not only the single token_eos(), so we stop where HF stops.
        vocab = llama_cpp.llama_model_get_vocab(self.llm.model)
        results = []
        for prompt in prompts:
            self.llm.reset()
            tokens = self._tokens(prompt)
            self._check_room(len(tokens))
            self.llm.eval(tokens)
            new_ids: list[int] = []
            for _ in range(max_new_tokens):
                next_id = int(np.argmax(self._last_logits()))  # greedy
                if llama_cpp.llama_vocab_is_eog(vocab, next_id):
                    break
                new_ids.append(next_id)
                self._check_room(self.llm.n_tokens + 1)
                self.llm.eval([next_id])
            text = self.llm.detokenize(new_ids).decode("utf-8", errors="ignore")
            results.append(GenerationResult(prompt=prompt, text=text, token_ids=new_ids))
        return results

    def get_logits(self, prompt: str) -> np.ndarray:
        self.llm.reset()
        tokens = self._tokens(prompt)
        self._check_room(len(tokens))
        self.llm.eval(tokens)
        return self._last_logits()

    def get_activations(self, prompt: str,
                        layers: list[int] | None = None) -> dict[int, np.ndarray]:
        """Hidden state of the last prompt token, numbered like HFRunner:
        0 = embedding output, i = output of layer i, and the last index is after
        the final norm (HF applies that norm to its last hidden state too).

        How: while llama.cpp computes the model it can call a Python function
        (an "eval callback") for each named intermediate tensor. We open a
        second, temporary context on the already loaded model with that
        callback switched on, run the prompt once, and copy out the tensors.
        """
        ggml = _ggml_lib()
        model = self.llm.model  # C pointer to the loaded weights
        n_embd = llama_cpp.llama_model_n_embd(model)
        n_layer = llama_cpp.llama_model_n_layer(model)
        # llama.cpp's tensor names -> HF-style index. The embedding output is
        # called "embd" in recent llama.cpp and "inp_embd" in older versions.
        # Models with learned position embeddings (GPT-2) add them next, and
        # llama.cpp names that sum "inpL". HF's index 0 includes them, so
        # "inpL" wins over "embd" when a model has it.
        wanted = {"embd": 0, "inp_embd": 0, "inpL": 0, "result_norm": n_layer}
        wanted.update({f"l_out-{i}": i + 1 for i in range(n_layer - 1)})
        acts: dict[int, np.ndarray] = {}
        with_positions: list[bool] = []  # non-empty once "inpL" was seen

        def on_tensor(tensor, ask, user_data):
            name = ggml.ggml_get_name(tensor).decode()
            if ask:  # first llama.cpp asks "do you want this one?"
                return name in wanted
            n = ggml.ggml_nelements(tensor)
            if ggml.ggml_nbytes(tensor) != 4 * n:  # 4 bytes per value = float32
                raise RuntimeError(f"tensor {name} is not float32")
            buf = (ctypes.c_float * n)()
            ggml.ggml_backend_tensor_get(tensor, buf, 0, 4 * n)
            rows = np.frombuffer(buf, dtype=np.float32).reshape(-1, n_embd)
            if name == "inpL":
                with_positions.append(True)
            elif name in ("embd", "inp_embd") and with_positions:
                return True  # index 0 already holds embeddings + positions
            acts[wanted[name]] = rows[-1].copy()  # one row per token; keep the last
            return True  # carry on computing

        tokens = self._tokens(prompt)
        callback = llama_cpp.ggml_backend_sched_eval_callback(on_tensor)
        params = llama_cpp.llama_context_default_params()
        # Room for the whole prompt in one pass, so each tensor is seen once.
        params.n_ctx = params.n_batch = params.n_ubatch = max(len(tokens), 8)
        params.cb_eval = callback
        ctx = llama_cpp.llama_init_from_model(model, params)
        if not ctx:
            raise RuntimeError("llama.cpp could not create a context")
        try:
            token_array = (llama_cpp.llama_token * len(tokens))(*tokens)
            batch = llama_cpp.llama_batch_get_one(token_array, len(tokens))
            if llama_cpp.llama_decode(ctx, batch) != 0:
                raise RuntimeError("llama.cpp failed to run the prompt")
        finally:
            llama_cpp.llama_free(ctx)  # always release the temporary context

        missing = [i for i in range(n_layer + 1) if i not in acts]
        if missing:
            raise RuntimeError(f"llama.cpp gave no activations for layers {missing}")
        keep = sorted(acts) if layers is None else layers
        return {i: acts[i] for i in keep}
