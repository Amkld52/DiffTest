#!/usr/bin/env bash
# Everything for a fresh Colab or Kaggle GPU session, in one command:
# clone the repository, install the pinned libraries (CUDA builds of torch and
# llama.cpp), check the GPU, then run scripts/gpu_run.py (which downloads the
# model files with the hash check and runs the five models).
#
# NOT RUN ON A GPU YET: see docs/gpu_run.md for what was and was not tested.
#
# In a notebook cell:
#   !git clone -b <branch> https://github.com/Amkld52/DiffTest.git
#   !bash DiffTest/scripts/gpu_colab.sh            # all five models
#   !bash DiffTest/scripts/gpu_colab.sh --model-index 0 --runs 5
# Extra arguments are passed on to gpu_run.py.
set -euo pipefail

# Work inside the repository, cloning it first if this is run from elsewhere.
if [ -f scripts/gpu_run.py ]; then
  :
elif [ -f DiffTest/scripts/gpu_run.py ]; then
  cd DiffTest
else
  git clone -b "${DIFFTEST_BRANCH:-main}" https://github.com/Amkld52/DiffTest.git
  cd DiffTest
fi

# The versions come from requirements.txt, so they cannot drift from the CPU
# pins. requirements.txt pins the CPU build of torch ("+cpu"); the same
# version built for CUDA 12.8 is installed instead.
TORCH=$(grep '^torch==' requirements.txt | sed -e 's/^torch==//' -e 's/+cpu$//')
LLAMA=$(grep '^llama_cpp_python==' requirements.txt | sed -e 's/^llama_cpp_python==//')
echo "torch $TORCH (CUDA 12.8 build), llama_cpp_python $LLAMA (compiled with CUDA)"

pip install "torch==$TORCH" --index-url https://download.pytorch.org/whl/cu128
grep -v -e '^torch==' -e '^llama_cpp_python==' requirements.txt > req-gpu.txt
# bitsandbytes (int8/int4) is not pinned: it needs a GPU, so requirements.txt
# leaves it out. gpu_run.py records the version installed (gpu_env.json).
pip install -r req-gpu.txt bitsandbytes
pip install -e . --no-deps
# llama.cpp with CUDA, compiled from source (about 10-20 minutes).
CMAKE_ARGS="-DGGML_CUDA=on" pip install --no-cache-dir "llama_cpp_python==$LLAMA"

python -c "import torch, llama_cpp; print('GPU:', torch.cuda.get_device_name(0), \
'| llama.cpp GPU offload:', llama_cpp.llama_supports_gpu_offload())"
python scripts/gpu_run.py "$@"
