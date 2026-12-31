"""Does each GGUF file turn the prompts into the same token ids as Hugging Face?

A GGUF file carries its own copy of the tokenizer. If it splits text
differently from the HF tokenizer, the two engines see different inputs and a
comparison would be unfair (this happened with H2O Danube3, docs/more_models.md).
So before a GGUF is used, its token ids are checked on every prompt: the 129
(category + extended) and the 105 varied prompts.

Only the tokenizers are loaded (llama.cpp with vocab_only), not the weights.
Exit code 1, with the first mismatches listed, if any file disagrees.

Usage: python scripts/check_gguf_tokens.py --model ... --gguf ... [--all-variants]
"""
import argparse
import sys
from pathlib import Path

import benchmark as b
from collect_runs import PROMPT_SETS


def check(path, tokenizer, texts):
    """Prompts whose token ids differ between the GGUF and HF tokenizers."""
    from llama_cpp import Llama
    llm = Llama(model_path=path, vocab_only=True, verbose=False)
    # Same call as LlamaCppRunner._tokens: no start token, like HF here.
    return [t for t in texts if tokenizer(t)["input_ids"]
            != llm.tokenize(t.encode("utf-8"), add_bos=False)]


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser()
    b.add_model_args(parser)
    parser.add_argument("--all-variants", action="store_true",
                        help="also check every GGUF_VARIANTS file of this model")
    args = parser.parse_args()
    b.use_model(args.model, args.gguf)
    texts = [t for _, t in PROMPT_SETS["extended"] + PROMPT_SETS["varied"]]
    tokenizer = AutoTokenizer.from_pretrained(b.MODEL)
    files = [b.GGUF]
    if args.all_variants:
        files += [path for path, _ in b.GGUF_VARIANTS.get(b.MODEL, {}).values()]
    bad = 0
    for path in files:
        if not Path(path).exists():
            print(f"MISSING  {path}")
            bad += 1
            continue
        differ = check(path, tokenizer, texts)
        print(f"{'OK' if not differ else 'DIFFERS':<8} {path}: {len(differ)} of {len(texts)} "
              "prompts tokenize differently")
        for t in differ[:3]:
            print(f"           e.g. {t[:60]!r}")
        bad += bool(differ)
    if bad:
        sys.exit(f"{bad} file(s) missing or tokenizing differently: do not use them")


if __name__ == "__main__":
    main()
