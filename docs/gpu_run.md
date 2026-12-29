# Running the GPU setups on a free GPU (Colab or Kaggle)

> **UNTESTED.** This guide and `scripts/gpu_run.py` were written on a
> CPU-only machine and have not been run on a GPU yet. Expect to fix small
> things the first time. Please note what you changed in NOTES.md.

The 129-prompt results (`docs/sample_size.md`, `docs/second_model.md`) cover
only the CPU setups. This runs the GPU ones on the same prompts: HF fp32 GPU,
fp16, int8, int4 and llama.cpp Q8 on the GPU. Both models (Qwen2.5-0.5B and
SmolLM2-360M) fit easily on a free 16 GB T4.

## 1. Start a GPU session

- **Colab:** Runtime > Change runtime type > T4 GPU.
- **Kaggle:** Settings > Accelerator > GPU T4, and turn Internet on.

## 2. Get the code and the pinned libraries

Run these in notebook cells (`!` runs a shell command, `%cd` changes folder):

```
!git clone -b claude/work https://github.com/Amkld52/DiffTest.git
%cd DiffTest

# The pinned torch in requirements.txt is the CPU build. Install the same
# version built for CUDA instead, then every other pin.
!pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
!grep -v -e '^torch==' -e '^llama_cpp_python==' requirements.txt > req-gpu.txt
!pip install -r req-gpu.txt bitsandbytes
!pip install -e . --no-deps

# llama.cpp with CUDA, compiled from source (about 10-20 minutes).
!CMAKE_ARGS="-DGGML_CUDA=on" pip install --no-cache-dir llama_cpp_python==0.3.37
```

`bitsandbytes` is not pinned in requirements.txt (it needs a GPU), so note
the version that gets installed. If the GPU llama.cpp build fails, the script
still runs every other setup and lists "llama.cpp q8 cuda" as failed.

## 3. Check, then run

```
!python -c "import torch, llama_cpp; print(torch.cuda.get_device_name(0), llama_cpp.llama_supports_gpu_offload())"
!python scripts/gpu_run.py --runs 3
```

The first line should print the GPU's name and `True`. The run collects
every setup for both models (the GGUF files are downloaded into `models/`),
then works out correctness, speed and the Pareto table. Rough guess, not
measured: 30-60 minutes. One model only: `--model-index 0` (Qwen) or `1`.

## 4. Bring the results back

The script writes `results/gpu_summary.zip` (a few small files per model:
`correctness-extended.json`, `benchmark.json`, `pareto-extended.md/.svg`,
`sample_compare.md`). Download it (Colab: Files panel, right-click,
Download). Copy the tables you need into `docs/` by hand. The raw runs
(about 90 MB per setup) stay on the GPU machine and are not committed.

## What to look out for

- **The reference is collected again** on the GPU machine (HF fp32 on its
  CPU), so every number comes from the same library versions. Expect it to
  match the laptop's reference closely, but not necessarily bit for bit.
- **int8 and int4** use bitsandbytes, whose kernels differ between GPU
  generations. A T4 result may not match the laptop GPU's 21-prompt numbers.
- **Speed** on a shared cloud GPU varies even more than on a laptop. Use the
  range over `--runs 3`, not a single number, and don't compare speeds
  across machines.
- **GPU llama.cpp:** the runner refuses `n_gpu_layers` when the installed
  build has no CUDA support, so a "cuda" result really ran on the GPU.
