"""Do two tokenizers turn the same prompts into the same token ids?

Two engines can only be compared fairly if they see the same input. A GGUF
file carries its own copy of the tokenizer, and it can split text
differently from the Hugging Face tokenizer of the same model (DiffTest found
this for H2O Danube3 on every prompt, and for SmolLM2's "\\n\\n" in one prompt).

This module is optional and does not change any runner:

    mismatches = compare(hf_tokenizer(model_id), gguf_tokenizer(path), prompts)

`compare` takes two functions that turn a text into a list of ids, so any
tokenizer can be checked. The ONNX Runtime runner uses the HF tokenizer of the
same model commit, so it can be checked with `hf_tokenizer(model_id, revision)`.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

Tokenize = Callable[[str], list[int]]


@dataclass
class Mismatch:
    prompt: str
    reference_ids: list[int]
    other_ids: list[int]

    @property
    def first_difference(self) -> int:
        """Index of the first differing token (the shorter length if one is a
        prefix of the other)."""
        for i, (a, b) in enumerate(zip(self.reference_ids, self.other_ids)):
            if a != b:
                return i
        return min(len(self.reference_ids), len(self.other_ids))


def compare(reference: Tokenize, other: Tokenize, prompts: Iterable[str]) -> list[Mismatch]:
    """Every prompt whose token ids differ between the two tokenizers."""
    out = []
    for prompt in prompts:
        a, b = list(reference(prompt)), list(other(prompt))
        if a != b:
            out.append(Mismatch(prompt, a, b))
    return out


def hf_tokenizer(model_id: str, revision: str | None = None) -> Tokenize:
    """The Hugging Face tokenizer, as the HF and ONNX runners use it."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    return lambda text: tok(text)["input_ids"]


def gguf_tokenizer(path: str) -> Tokenize:
    """The tokenizer stored in a GGUF file, called as LlamaCppRunner does
    (no start token added). Loads only the vocabulary, not the weights."""
    from llama_cpp import Llama
    llm = Llama(model_path=path, vocab_only=True, verbose=False)
    return lambda text: llm.tokenize(text.encode("utf-8"), add_bos=False)
