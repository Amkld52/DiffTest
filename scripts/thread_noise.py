"""Do the CPU thread count and batch size change the outputs? Data only.

On the 21 category prompts, for one model and one engine at a time:
  hf        torch.set_num_threads(T) for T in THREADS (batch 1), and batch
            sizes 2, 4 and 8 at T threads (right padding, each prompt's logits
            read at its own last token, so padding cannot leak in)
  llamacpp  Llama(n_threads=T, n_threads_batch=T)
  onnx      SessionOptions.intra_op_num_threads = T
Every setting is compared with the first one (1 thread, batch 1):
  bit_identical  all next-token logits exactly equal (every prompt)
  max_abs_diff   largest logit difference
  mean_kl        mean KL between the next-token distributions
  top1_changed   prompts whose most likely next token changed
  token_match    share of 8 greedy tokens that match (thread settings only)

Engines are run one at a time, each in a fresh process (--engine all does
this), so only one model is in memory. Writes
results/<model>/thread_noise.json.

Usage: python scripts/thread_noise.py [--model ... --gguf ...] [--engine all]
"""
import argparse
import json
import os
import subprocess
import sys

import benchmark as b
import numpy as np
from category_prompts import PROMPTS
from correctness import kl, token_match

THREADS = [1, 4, 8, os.cpu_count() or 8]
BATCHES = [2, 4, 8]
N_NEW = 8
TEXTS = [t for _, t in PROMPTS]


def compare(base, other):
    """Scores of one setting against the baseline setting."""
    logits_a, logits_b = base["logits"], other["logits"]
    out = {"bit_identical": all(np.array_equal(x, y) for x, y in zip(logits_a, logits_b)),
           "max_abs_diff": float(max(np.max(np.abs(x - y)) for x, y in zip(logits_a, logits_b))),
           "mean_kl": float(np.mean([kl(x, y) for x, y in zip(logits_a, logits_b)])),
           "top1_changed": int(sum(np.argmax(x) != np.argmax(y)
                                   for x, y in zip(logits_a, logits_b)))}
    if base.get("tokens") and other.get("tokens"):
        out["token_match"] = float(np.mean([token_match(x, y) for x, y in
                                            zip(base["tokens"], other["tokens"])]))
    return out


def outputs(runner, generate=True):
    """Next-token logits for every prompt, plus greedy tokens if asked."""
    result = {"logits": [runner.get_logits(t) for t in TEXTS]}
    if generate:
        result["tokens"] = [g.token_ids for g in runner.generate(TEXTS, N_NEW)]
    return result


def hf_batched_logits(runner, batch):
    """Next-token logits computed `batch` prompts at a time (right padding)."""
    import torch
    tok = runner.tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    logits = []
    for start in range(0, len(TEXTS), batch):
        chunk = TEXTS[start:start + batch]
        enc = tok(chunk, return_tensors="pt", padding=True)
        with torch.no_grad():
            out = runner.model(**enc).logits
        lengths = enc["attention_mask"].sum(dim=1)
        for i, n in enumerate(lengths):
            logits.append(out[i, int(n) - 1, :].float().numpy())
    return {"logits": logits}


def run_engine(engine):
    """All settings for one engine, in this process."""
    settings = {}
    if engine == "hf":
        import torch

        from difftest.runners.hf import HFRunner
        runner = HFRunner()
        runner.load(b.MODEL, precision="fp32", device="cpu")
        for t in THREADS:
            torch.set_num_threads(t)
            settings[f"threads={t}"] = outputs(runner)
        torch.set_num_threads(THREADS[-1])
        for size in BATCHES:
            settings[f"batch={size}"] = hf_batched_logits(runner, size)
    elif engine == "llamacpp":
        from llama_cpp import Llama

        from difftest.runners.llamacpp import LlamaCppRunner
        for t in THREADS:
            runner = LlamaCppRunner()
            # Same settings as LlamaCppRunner.load, plus the thread count.
            runner.llm = Llama(model_path=b.GGUF, n_ctx=2048, n_threads=t, n_threads_batch=t,
                               logits_all=True, verbose=False)
            settings[f"threads={t}"] = outputs(runner)
            del runner
    elif engine == "onnx":
        import onnxruntime as ort

        from difftest.runners.onnxrt import OnnxRuntimeRunner
        runner = OnnxRuntimeRunner()
        runner.load(b.MODEL)
        for t in THREADS:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = t
            opts.inter_op_num_threads = 1
            runner.session = ort.InferenceSession(str(runner.export_dir / "model.onnx"),
                                                  sess_options=opts,
                                                  providers=["CPUExecutionProvider"])
            settings[f"threads={t}"] = outputs(runner)
    else:
        raise ValueError(engine)
    names = list(settings)
    return {name: compare(settings[names[0]], settings[name]) for name in names[1:]} | {
        "baseline": names[0]}


def main():
    parser = argparse.ArgumentParser()
    b.add_model_args(parser)
    parser.add_argument("--engine", default="all", choices=["all", "hf", "llamacpp", "onnx"])
    args = parser.parse_args()
    b.use_model(args.model, args.gguf)
    out_path = b.results_dir() / "thread_noise.json"
    if args.engine != "all":  # child process: one engine, print JSON
        print("RESULT " + json.dumps(run_engine(args.engine)))
        return
    results = {"model": b.MODEL, "prompts": len(TEXTS), "threads": THREADS,
               "batches": BATCHES, "engines": {}}
    failed = []
    for engine in ["hf", "llamacpp", "onnx"]:  # one model in memory at a time
        print(f"running {engine} ...", flush=True)
        proc = subprocess.run([sys.executable, __file__, "--engine", engine, "--model",
                               b.MODEL, "--gguf", b.GGUF], capture_output=True, text=True,
                              check=False)
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
        if proc.returncode != 0 or not lines:
            print(f"  {engine} failed: {proc.stderr.strip()[-2000:]}")
            failed.append(engine)
            continue
        results["engines"][engine] = json.loads(lines[-1][len("RESULT "):])
        for name, r in results["engines"][engine].items():
            if name != "baseline":
                print(f"  {name:<11} bit-identical {r['bit_identical']!s:<5} max |diff| "
                      f"{r['max_abs_diff']:.2e}  mean KL {r['mean_kl']:.2e}  "
                      f"top-1 changed {r['top1_changed']}  token match "
                      f"{r.get('token_match', '-')}")
    out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"saved {out_path}")
    if failed:  # the results above are incomplete: say so with the exit code
        sys.exit(f"failed engines: {', '.join(failed)}")


if __name__ == "__main__":
    main()
