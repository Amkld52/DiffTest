"""Runs examples/tiny/run_example.py end to end (tiny model, CPU, 1-3 minutes)."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ["torch", "transformers", "onnxruntime"]),
    reason="needs torch, transformers and onnxruntime")
def test_tiny_example_runs_and_matches_expected(tmp_path):
    proc = subprocess.run([sys.executable, str(ROOT / "examples/tiny/run_example.py"),
                           str(tmp_path)], capture_output=True, text=True, check=False,
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})  # CPU only
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "scores match" in proc.stdout
