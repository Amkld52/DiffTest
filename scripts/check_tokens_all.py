"""Token-id check for every model and every tokenizer DiffTest uses.

For each model, on all 234 prompts (129 extended + 105 varied), compares the
HF tokenizer (the reference) with:
  - every GGUF file (Q8_0 and the variants in GGUF_VARIANTS);
  - the tokenizer the ONNX Runtime runner uses (HF at the exported commit,
    from the saved ONNX run's model_version), where a saved ONNX run exists.
H2O Danube3-500M, which was left out of the comparisons, is included to
document why. Uses difftest.tokcheck; only tokenizers are loaded.

Writes docs/figures/token_check.json: for every file, the number of
mismatching prompts and each one's text, both id lists and where they first
differ. Exits 1 if any file mismatches (expected: SmolLM2 and Danube3).

Usage: python scripts/check_tokens_all.py
"""
import json
import sys
from pathlib import Path

import benchmark as b
from collect_runs import PROMPT_SETS, run_dir

from difftest.collect import load_run
from difftest.tokcheck import compare, gguf_tokenizer, hf_tokenizer

Q8 = {"Qwen/Qwen2.5-0.5B-Instruct": "models/qwen2.5-0.5b-instruct-q8_0.gguf",
      "HuggingFaceTB/SmolLM2-360M-Instruct": "models/smollm2-360m-instruct-q8_0.gguf",
      "ibm-granite/granite-4.0-350m": "models/granite-4.0-350m-Q8_0.gguf",
      "EleutherAI/pythia-410m": "models/pythia-410m.Q8_0.gguf",
      "openai-community/gpt2-medium": "models/gpt2-medium.Q8_0.gguf",
      # Not used in any comparison; checked to document why it was left out.
      "h2oai/h2o-danube3-500m-chat": "models/h2o-danube3-500m-chat-Q8_0.gguf"}
OUT = Path("docs/figures/token_check.json")


def main():
    prompts = [t for _, t in PROMPT_SETS["extended"] + PROMPT_SETS["varied"]]
    result, bad = {"prompts": len(prompts), "models": {}}, []
    for model, q8 in Q8.items():
        reference = hf_tokenizer(model)
        others = {Path(q8).name: ("gguf", q8)}
        others |= {Path(p).name: ("gguf", p) for p, _ in b.GGUF_VARIANTS.get(model, {}).values()}
        b.use_model(model, q8)
        if (run_dir("onnxruntime fp32 cpu", "extended") / "run.json").exists():
            rev = load_run(run_dir("onnxruntime fp32 cpu", "extended")).info["model_version"]
            others[f"ONNX runner (HF tokenizer @ {rev[:7]})"] = ("hf", rev)
        result["models"][model] = {}
        for name, (kind, where) in others.items():
            if kind == "gguf" and not Path(where).exists():
                result["models"][model][name] = {"missing": True}
                bad.append(name)
                continue
            other = gguf_tokenizer(where) if kind == "gguf" else hf_tokenizer(model, where)
            found = compare(reference, other, prompts)
            result["models"][model][name] = {
                "mismatches": len(found),
                "prompts": [{"prompt": m.prompt, "first_difference": m.first_difference,
                             "reference_ids": m.reference_ids, "other_ids": m.other_ids}
                            for m in found]}
            print(f"{model:<36} {name:<44} {len(found):>3} of {len(prompts)} differ")
            if found:
                bad.append(name)
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved {OUT}")
    if bad:
        sys.exit(f"{len(bad)} tokenizer(s) differ from the reference or are missing")


if __name__ == "__main__":
    main()
