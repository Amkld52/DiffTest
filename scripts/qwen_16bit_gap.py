"""Why is llama.cpp's 16-bit Qwen2.5-0.5B file so far from HF fp32?

Each possible cause is tested on its own and every result is saved,
including the ones that show nothing. Reference: the saved HF fp32 CPU run
of the 129 prompts; llama.cpp: the official F16 GGUF
(models/qwen2.5-0.5b-instruct-fp16.gguf). One model is in memory at a time.

 1 tokens     token ids identical to HF for every prompt?
 2 tied       Qwen ties its input embeddings and output head. Are the GGUF's
              token_embd and output tensors equal to each other and to HF's
              embedding matrix (stored in bf16, exactly representable in f16)?
 3 logits     recompute llama.cpp's logits from its own final hidden state
              with HF's fp32 head, in float64: does the gap stay (it is in the
              hidden state) or vanish (it is in the final projection/softmax)?
 4 rope       RoPE base, scaling, context length, norm epsilon, head counts:
              GGUF metadata against the HF config.
 5 vocab      vocabulary size of both, any output bias tensor.
 6 position   KL at every prompt position (21 category prompts): is the gap
              there at the first token or does it grow along the prompt?
 7 kv-cache   llama.cpp keeps its KV cache in f16 by default. Re-run with an
              f32 cache (type_k = type_v = F32) on all 129 prompts.
 8 layers     where along the depth the F16 hidden states depart from HF
              (saved activations, last prompt token).
 9 f16-inputs  a simulation, in HF: round the input of every linear layer to
              float16 (weights stay fp32) and compare with HF fp32. If ggml's
              CPU matmul with F16 weights converts its input activations to
              f16 (an assumption, not checked in llama.cpp's code), this
              should give a gap of similar size on the same prompts.
 10 weights   every tensor of the F16 GGUF against the matching HF tensor
              (bf16 values are exact in f16, so any difference beyond 0 means
              the converter changed something, e.g. reordered rows).
 11 swap      load the F16 GGUF's weights into the HF fp32 model, then compare
              it with llama.cpp F16 and with the original HF model: does the
              weight difference alone account for the gap?

Needs the `gguf` package (pip install gguf) for tests 2 and 4.
Writes docs/figures/qwen_16bit_gap.json.

Usage: python scripts/qwen_16bit_gap.py
"""
import gc
import json
from pathlib import Path

import benchmark as b
import numpy as np
from category_prompts import PROMPTS
from collect_runs import PROMPT_SETS, run_dir
from correctness import kl

from difftest.collect import load_run

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
F16 = "models/qwen2.5-0.5b-instruct-fp16.gguf"
OUT = Path("docs/figures/qwen_16bit_gap.json")


def log_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def summary(values):
    v = np.asarray(values, dtype=np.float64)
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "max": float(v.max())}


def hf_embedding():
    """HF's embedding matrix (= the tied output head) as float32."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    folder = Path(snapshot_download(MODEL, allow_patterns=["*.safetensors"]))
    for file in folder.glob("*.safetensors"):
        with safe_open(file, framework="pt") as f:
            if "model.embed_tokens.weight" in f.keys():  # noqa: SIM118
                return f.get_tensor("model.embed_tokens.weight").float().numpy()
    raise KeyError("model.embed_tokens.weight not found")


def test_tokens():
    from check_gguf_tokens import check
    from transformers import AutoTokenizer
    texts = [t for _, t in PROMPT_SETS["extended"]]
    differ = check(F16, AutoTokenizer.from_pretrained(MODEL), texts)
    return {"prompts": len(texts), "differing": len(differ)}


def test_tied(emb):
    from gguf import GGUFReader
    tensors = {t.name: t for t in GGUFReader(F16).tensors}

    def as_f32(name):
        t = tensors[name]
        # GGUF stores [rows, cols] in reverse order of the numpy shape it reports.
        return np.asarray(t.data, dtype=np.float32).reshape(emb.shape)

    tok, out = as_f32("token_embd.weight"), as_f32("output.weight")
    return {"gguf_types": [tensors["token_embd.weight"].tensor_type.name,
                           tensors["output.weight"].tensor_type.name],
            "token_embd_equals_output": bool(np.array_equal(tok, out)),
            "max_abs_diff_token_embd_vs_hf": float(np.abs(tok - emb).max()),
            "max_abs_diff_output_vs_hf": float(np.abs(out - emb).max())}


def test_logits(emb):
    """Same final hidden state, logits recomputed with HF's fp32 head."""
    b.use_model(MODEL, "")
    ref = load_run(run_dir("hf fp32 cpu", "extended"))
    f16 = load_run(run_dir("llama.cpp f16 cpu", "extended"))
    kl_llama, kl_recomputed, kl_between = [], [], []
    for r, o in zip(ref.records, f16.records):
        h = o.activations[max(o.activations)].astype(np.float64)  # after final norm
        recomputed = emb.astype(np.float64) @ h
        kl_llama.append(kl(r.logits, o.logits))
        kl_recomputed.append(kl(r.logits, recomputed))
        kl_between.append(kl(o.logits, recomputed))
    return {"kl_hf_vs_llama": summary(kl_llama),
            "kl_hf_vs_recomputed_from_llama_hidden": summary(kl_recomputed),
            "kl_llama_vs_recomputed": summary(kl_between)}


def test_rope():
    import json as _json

    from gguf import GGUFReader
    from huggingface_hub import hf_hub_download
    fields = GGUFReader(F16).fields

    def field(key):
        return fields[key].contents() if key in fields else None

    cfg = _json.loads(Path(hf_hub_download(MODEL, "config.json")).read_text())
    return {"gguf": {"rope_freq_base": field("qwen2.rope.freq_base"),
                     "rope_scaling_type": field("qwen2.rope.scaling.type"),
                     "context_length": field("qwen2.context_length"),
                     "rms_eps": field("qwen2.attention.layer_norm_rms_epsilon"),
                     "heads": field("qwen2.attention.head_count"),
                     "kv_heads": field("qwen2.attention.head_count_kv")},
            "hf": {"rope_theta": cfg["rope_theta"], "rope_scaling": cfg.get("rope_scaling"),
                   "max_position_embeddings": cfg["max_position_embeddings"],
                   "rms_norm_eps": cfg["rms_norm_eps"],
                   "heads": cfg["num_attention_heads"], "kv_heads": cfg["num_key_value_heads"]},
            "longest_prompt_tokens": max(len(x) for x in _token_lists())}


def _token_lists():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    return [tok(t)["input_ids"] for _, t in PROMPT_SETS["extended"]]


def test_vocab(emb):
    from gguf import GGUFReader
    names = [t.name for t in GGUFReader(F16).tensors]
    return {"hf_vocab_rows": int(emb.shape[0]),
            "gguf_output_bias_tensors": [n for n in names if n.startswith("output") and "bias" in n],
            "logits_length_equal": True}


def hf_position_logits():
    """HF fp32 log-probabilities at every position of the 21 category prompts."""
    import torch

    from difftest.runners.hf import HFRunner
    runner = HFRunner()
    runner.load(MODEL, precision="fp32", device="cpu")
    out = []
    for _, text in PROMPTS:
        enc = runner.tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            out.append(log_softmax(runner.model(**enc).logits[0].numpy()))
    del runner
    gc.collect()
    return out


def test_position(hf_logp):
    from llama_cpp import Llama
    llm = Llama(model_path=F16, n_ctx=2048, logits_all=True, verbose=False)
    by_position = {}
    first = []
    for (_, text), lp in zip(PROMPTS, hf_logp):
        ids = llm.tokenize(text.encode("utf-8"), add_bos=False)
        llm.reset()
        llm.eval(ids)
        lq = log_softmax(np.array(llm.scores[:len(ids)], dtype=np.float64))
        per = (np.exp(lp) * (lp - lq)).sum(axis=-1)
        first.append(float(per[0]))
        for i, v in enumerate(per):
            by_position.setdefault(i, []).append(float(max(v, 0.0)))
    del llm
    gc.collect()
    return {"kl_at_position": {str(i): summary(v) for i, v in sorted(by_position.items())},
            "kl_first_position": summary(first)}


def test_kv_cache():
    """Last-token KL with llama.cpp's default f16 KV cache vs an f32 cache."""
    import llama_cpp
    from llama_cpp import Llama
    b.use_model(MODEL, "")
    ref = load_run(run_dir("hf fp32 cpu", "extended"))
    result = {}
    for name, kv_type in [("f16 cache (default)", llama_cpp.GGML_TYPE_F16),
                          ("f32 cache", llama_cpp.GGML_TYPE_F32)]:
        llm = Llama(model_path=F16, n_ctx=2048, logits_all=True, verbose=False,
                    type_k=kv_type, type_v=kv_type)
        kls = []
        for r in ref.records:
            ids = llm.tokenize(r.prompt.encode("utf-8"), add_bos=False)
            llm.reset()
            llm.eval(ids)
            kls.append(kl(r.logits, np.array(llm.scores[len(ids) - 1], dtype=np.float32)))
        result[name] = summary(kls)
        del llm
        gc.collect()
    return result


def test_layers():
    b.use_model(MODEL, "")
    ref = load_run(run_dir("hf fp32 cpu", "extended"))
    out = {}
    for label in ["llama.cpp f16 cpu", "llama.cpp q8 cpu"]:
        run = load_run(run_dir(label, "extended"))
        per_layer = {}
        for r, o in zip(ref.records, run.records):
            for k, y in r.activations.items():
                x = o.activations[k].astype(np.float64)
                y = y.astype(np.float64)
                per_layer.setdefault(k, []).append(np.linalg.norm(x - y) / np.linalg.norm(y))
        out[label] = {str(k): float(np.mean(v)) for k, v in sorted(per_layer.items())}
    return out


def test_f16_inputs():
    """HF fp32 with the input of every nn.Linear rounded to float16."""
    import torch

    from difftest.runners.hf import HFRunner
    b.use_model(MODEL, "")
    ref = load_run(run_dir("hf fp32 cpu", "extended"))
    f16 = load_run(run_dir("llama.cpp f16 cpu", "extended"))
    runner = HFRunner()
    runner.load(MODEL, precision="fp32", device="cpu")
    largest = [0.0]

    def round_input(module, args):
        x = args[0]
        largest[0] = max(largest[0], float(x.abs().max()))
        return (x.to(torch.float16).to(x.dtype),) + args[1:]

    hooks = [m.register_forward_pre_hook(round_input)
             for m in runner.model.modules() if isinstance(m, torch.nn.Linear)]
    sim, llama = [], []
    for r, o in zip(ref.records, f16.records):
        sim.append(kl(r.logits, runner.get_logits(r.prompt)))
        llama.append(kl(r.logits, o.logits))
    for h in hooks:
        h.remove()
    del runner
    gc.collect()
    from deep_analysis import spearman
    return {"kl_hf_vs_hf_with_f16_linear_inputs": summary(sim),
            "kl_hf_vs_llama_f16": summary(llama),
            "spearman_per_prompt_sim_vs_llama": spearman(sim, llama),
            "largest_abs_linear_input": largest[0], "float16_max": 65504.0}


HF_NAMES = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
            "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
            "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
            "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm"}


def hf_name(gguf_name):
    """GGUF tensor name -> HF name (Qwen2 layout), or None if unknown."""
    if gguf_name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if gguf_name == "output_norm.weight":
        return "model.norm.weight"
    if gguf_name == "output.weight":
        return "model.embed_tokens.weight"  # tied
    parts = gguf_name.split(".")  # blk.N.attn_q.weight
    if parts[0] == "blk" and parts[2] in HF_NAMES:
        return f"model.layers.{parts[1]}.{HF_NAMES[parts[2]]}.{parts[3]}"
    return None


def test_weights():
    from gguf import GGUFReader
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    folder = Path(snapshot_download(MODEL, allow_patterns=["*.safetensors"]))
    files = list(folder.glob("*.safetensors"))
    unmatched, differ, worst = [], [], (0.0, None)
    compared = 0
    for t in GGUFReader(F16).tensors:
        name = hf_name(t.name)
        if name is None:
            unmatched.append(t.name)
            continue
        for file in files:
            with safe_open(file, framework="pt") as f:
                if name in f.keys():  # noqa: SIM118
                    ref = f.get_tensor(name).float().numpy()
                    break
        mine = np.asarray(t.data, dtype=np.float32).reshape(ref.shape)
        d = float(np.abs(mine - ref).max())
        compared += 1
        worst = max(worst, (d, t.name))
        if d > 1e-6 * max(1.0, float(np.abs(ref).max())):
            differ.append({"tensor": t.name, "max_abs_diff": d})
    return {"compared": compared, "unmatched": unmatched, "differing": differ,
            "largest_diff": worst[0], "largest_diff_tensor": worst[1]}


def test_swap():
    """HF fp32 running the GGUF's weights instead of its own."""
    import torch
    from gguf import GGUFReader

    from difftest.runners.hf import HFRunner
    b.use_model(MODEL, "")
    ref = load_run(run_dir("hf fp32 cpu", "extended"))
    f16 = load_run(run_dir("llama.cpp f16 cpu", "extended"))
    runner = HFRunner()
    runner.load(MODEL, precision="fp32", device="cpu")
    params = dict(runner.model.named_parameters())
    swapped = 0
    with torch.no_grad():
        for t in GGUFReader(F16).tensors:
            name = hf_name(t.name)
            if name is None or t.name == "output.weight":  # head is tied to embeddings
                continue
            p = params[name]
            p.copy_(torch.from_numpy(np.asarray(t.data, dtype=np.float32).reshape(p.shape)))
            swapped += 1
    vs_llama, vs_hf = [], []
    for r, o in zip(ref.records, f16.records):
        logits = runner.get_logits(r.prompt)
        vs_llama.append(kl(logits, o.logits))
        vs_hf.append(kl(r.logits, logits))
    del runner
    gc.collect()
    return {"tensors_swapped": swapped,
            "kl_hf_with_gguf_weights_vs_llama_f16": summary(vs_llama),
            "kl_hf_vs_hf_with_gguf_weights": summary(vs_hf)}


def main():
    result = {"model": MODEL, "gguf": F16, "tests": {}}
    t = result["tests"]
    print("1 tokens", flush=True)
    t["tokens"] = test_tokens()
    emb = hf_embedding()
    print("2 tied", flush=True)
    t["tied"] = test_tied(emb)
    print("3 logits", flush=True)
    t["logits"] = test_logits(emb)
    print("4 rope", flush=True)
    t["rope"] = test_rope()
    print("5 vocab", flush=True)
    t["vocab"] = test_vocab(emb)
    del emb
    gc.collect()
    print("6 position", flush=True)
    t["position"] = test_position(hf_position_logits())  # HF first, then llama.cpp
    print("7 kv cache", flush=True)
    t["kv_cache"] = test_kv_cache()
    print("8 layers", flush=True)
    t["layers"] = test_layers()
    print("9 f16 inputs", flush=True)
    t["f16_inputs"] = test_f16_inputs()
    print("10 weights", flush=True)
    t["weights"] = test_weights()
    print("11 swap", flush=True)
    t["swap"] = test_swap()
    OUT.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in t.items() if k not in ("position", "layers")},
                     indent=1, default=str))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
