# Do CPU threads and batch size change the outputs?

Source: `results/<model>/thread_noise.json`, from `scripts/thread_noise.py`.
Data only.

**Method.** The 21 category prompts, one engine at a time, each in a fresh
process. Every setting is compared with 1 thread and batch 1, on the
next-token logits of every prompt and on 8 greedy tokens (thread settings
only).
- **HF fp32:** `torch.set_num_threads(T)`. Batches of 2, 4 and 8 prompts use
  right padding, and each prompt's logits are read at its own last token.
- **llama.cpp Q8:** `n_threads = n_threads_batch = T`.
- **ONNX Runtime fp32:** `intra_op_num_threads = T`.

T = 1, 4, 8 and 20 (this laptop has 20 logical CPUs).

**The thread settings really took effect.** For llama.cpp and ONNX Runtime
on SmolLM2, CPU time divided by wall time was 1.0 at 1 thread, against 19.8
(llama.cpp) and 19.3 (ONNX Runtime) at 20 threads. So their identical
outputs are not a setting being ignored.

**Limits.** Two models (Qwen2.5-0.5B, SmolLM2-360M), one CPU, 21 short
prompts, CPU only. GPU kernels were not tested.

## Results

| model | engine | setting | bit-identical to 1 thread, batch 1 | max \|logit diff\| | mean KL | top token changed | token match |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | HF fp32 | 4 threads | no | 8.6e-5 | 9.0e-12 | 0 | 1.00 |
| | | 8 threads | no | 8.6e-5 | 6.5e-12 | 0 | 1.00 |
| | | 20 threads | no | 9.6e-5 | 9.8e-12 | 0 | 1.00 |
| | | batch 2 / 4 / 8 | no | 6.7e-5 / 9.3e-5 / 1.1e-4 | 1.5e-11 / 1.5e-11 / 1.3e-11 | 0 | – |
| | llama.cpp Q8 | 4 / 8 / 20 threads | **yes** | 0 | 0 | 0 | 1.00 |
| | ONNX Runtime fp32 | 4 / 8 / 20 threads | **yes** | 0 | 0 | 0 | 1.00 |
| SmolLM2-360M | HF fp32 | 4 threads | yes | 0 | 0 | 0 | 1.00 |
| | | 8 threads | no | 2.8e-5 | 2.1e-12 | 0 | 1.00 |
| | | 20 threads | no | 3.1e-5 | 2.7e-12 | 0 | 1.00 |
| | | batch 2 / 4 / 8 | no | 3.1e-5 / 2.8e-5 / 3.1e-5 | 3.4e-12 / 3.2e-12 / 2.6e-12 | 0 | – |
| | llama.cpp Q8 | 4 / 8 / 20 threads | **yes** | 0 | 0 | 0 | 1.00 |
| | ONNX Runtime fp32 | 4 / 8 / 20 threads | **yes** | 0 | 0 | 0 | 1.00 |

## What it shows

- **llama.cpp and ONNX Runtime are bit-stable** across 1-20 threads on both
  models. Their results do not depend on how many cores the machine has.
- **HF (PyTorch) is not.** Changing the thread count (from 8 on SmolLM2,
  from 4 on Qwen) or the batch size changes logits by up to about 1e-4. It
  changed no top token and no generated token here.
- **The size of this HF thread noise is about that of switching engines.**
  Compare it with the HF-vs-ONNX "engine noise" in `docs/noise_floor.md`
  (mean KL 2.3e-11 on Qwen, 4.3e-12 on SmolLM2): thread and batch changes
  give 6.5e-12 to 1.5e-11 on Qwen and 2.1e-12 to 3.4e-12 on SmolLM2. It is far
  below the bf16 and Q8 differences (mean KL from about 5e-4 to 3e-2 over
  the five models, `docs/results.md`).

## What this means for DiffTest's numbers

- **The "rerun is bit-identical" result holds only at a fixed thread
  count.** It is in the noise-floor data (`docs/noise_floor.md`). All saved
  runs used PyTorch's default thread count on this machine, so they are
  consistent with each other.
- **Comparing HF runs from machines with different core counts** can show
  differences of about 1e-4 in the logits that have nothing to do with the
  setup under test. A noise threshold for HF-vs-HF comparisons should allow
  for that. Choosing that threshold is separate work (data only here).
- **Batching** (which DiffTest's runners never do; they generate one prompt
  at a time) gives differences of the same size.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES="" python scripts/thread_noise.py               # Qwen2.5-0.5B
CUDA_VISIBLE_DEVICES="" python scripts/thread_noise.py \
    --model HuggingFaceTB/SmolLM2-360M-Instruct --gguf models/smollm2-360m-instruct-q8_0.gguf
```

About 5 minutes per model. Run it from the repository root: the ONNX
runner's export folder (`models/onnx/`) is relative to the current folder.
