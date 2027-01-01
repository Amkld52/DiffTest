"""Tests for the GPU run (scripts/gpu_run.py, scripts/gpu_colab.sh) without a GPU.

No test here starts a GPU setup. The GPU check is replaced where needed, so
these tests behave the same on a machine that has a GPU.
"""
import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark as b
import gpu_run

has_docs = pytest.mark.skipif(not gpu_run.MANIFEST.exists(),
                              reason="docs/ is not in this copy (the docker image leaves it out)")


@has_docs
def test_every_model_has_one_q8_file_in_the_manifest():
    for model_id, gguf in gpu_run.MODELS:
        e = gpu_run.manifest_entry(gguf)
        assert e["file"] == gguf and len(e["sha256"]) == 64 and e["size"] > 0
        assert len(e["revision"]) == 40  # an exact commit, not a branch


@has_docs
def test_the_five_models_are_the_cpu_models():
    cpu = {m["model"] for m in json.loads(gpu_run.CPU_SUMMARY.read_text(encoding="utf-8"))}
    assert {m for m, _ in gpu_run.MODELS} == cpu


def test_setups_exist_and_the_dry_run_needs_no_gpu():
    assert set(gpu_run.SETUPS) <= set(b.CONFIGS) and "hf fp32 cpu" in gpu_run.SETUPS
    assert all(s.endswith(" cpu") for s in gpu_run.DRY_SETUPS)
    assert set(gpu_run.DRY_SETUPS) <= set(b.CONFIGS)


def test_arguments():
    args = gpu_run.parse_args([])
    assert args.runs == 5 and args.model_index is None and not args.dry_run
    assert len(gpu_run.plan(args)) == 5
    assert gpu_run.plan(gpu_run.parse_args(["--model-index", "3"]))[0][0] == "EleutherAI/pythia-410m"
    dry = gpu_run.plan(gpu_run.parse_args(["--dry-run"]))
    assert dry == [(gpu_run.DRY_MODEL, None, gpu_run.DRY_SETUPS, "category", 1)]
    for bad in (["--runs", "0"], ["--model-index", "5"]):
        with pytest.raises(SystemExit):
            gpu_run.parse_args(bad)


def test_without_a_gpu_the_real_run_refuses(monkeypatch):
    torch = pytest.importorskip("torch")  # the light CI job has no torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="--dry-run"):
        gpu_run.preflight(dry_run=False)
    assert gpu_run.preflight(dry_run=True)["cuda_available"] is False


def entry_for(tmp_path, content):
    from difftest.integrity import sha256
    f = tmp_path / "good.bin"
    f.write_bytes(content)
    return {"repo": "r/r", "file": "m.gguf", "revision": "c" * 40,
            "size": len(content), "sha256": sha256(f)}


def test_a_correct_file_on_disk_is_not_downloaded(tmp_path, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    e = entry_for(tmp_path, b"weights")
    (tmp_path / "m.gguf").write_bytes(b"weights")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda *a, **k: pytest.fail("must not download"))
    assert gpu_run.fetch_gguf(e, tmp_path) == tmp_path / "m.gguf"


def test_a_wrong_file_is_downloaded_again_at_the_pinned_commit(tmp_path, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    e = entry_for(tmp_path, b"weights")
    (tmp_path / "m.gguf").write_bytes(b"half")  # e.g. an interrupted download
    calls = []

    def fake_download(repo, name, revision, local_dir, force_download):
        calls.append((repo, name, revision, force_download))
        (Path(local_dir) / name).write_bytes(b"weights")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    gpu_run.fetch_gguf(e, tmp_path)
    assert calls == [("r/r", "m.gguf", "c" * 40, True)]


def test_a_file_that_still_does_not_match_stops_the_run(tmp_path, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    e = entry_for(tmp_path, b"weights")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, name, revision, local_dir, force_download:
                        (Path(local_dir) / name).write_bytes(b"other!!"))
    with pytest.raises(SystemExit, match="refusing to run"):
        gpu_run.fetch_gguf(e, tmp_path)


def test_zip_keeps_everything_under_gpu(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "results" / "a--b"
    folder.mkdir(parents=True)
    (folder / "benchmark.json").write_text("{}")
    (folder / "runs-extended").mkdir()  # raw runs are not zipped
    extra = tmp_path / "results" / "gpu_env.json"
    extra.write_text("{}")
    out = gpu_run.zip_results(["a/b"], "results/gpu_summary.zip", [extra])
    assert sorted(zipfile.ZipFile(out).namelist()) == ["gpu/a--b/benchmark.json",
                                                       "gpu/gpu_env.json"]


def test_version_check_says_when_the_hf_weights_differ(tmp_path, monkeypatch):
    from difftest import collect
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps([{"model": "m/x", "model_version": "a" * 40}]))
    for used, word in [("a" * 40, "the same"), ("b" * 40, "DIFFERS")]:
        monkeypatch.setattr(collect, "load_run",
                            lambda _d, used=used: type("R", (), {"info": {"model_version": used}}))
        assert word in gpu_run.version_check("m/x", "extended", summary)
    assert "no CPU run" in gpu_run.version_check("m/x", "extended", tmp_path / "missing.json")


def test_colab_script_is_valid_bash_and_reads_existing_pins():
    script = ROOT / "scripts/gpu_colab.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)  # syntax only, runs nothing
    text = script.read_text(encoding="utf-8")
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert any(r.startswith("torch==") and r.endswith("+cpu") for r in reqs)
    assert any(r.startswith("llama_cpp_python==") for r in reqs)
    assert "python scripts/gpu_run.py \"$@\"" in text


needs_runners = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ["torch", "transformers", "onnxruntime"]),
    reason="needs torch, transformers and onnxruntime")


@needs_runners
def test_dry_run_goes_through_every_step_on_cpu(tmp_path, monkeypatch):
    # The whole pipeline with the tiny model on CPU (about a minute): collect,
    # correctness, benchmark, Pareto, the version check and the zip.
    monkeypatch.chdir(tmp_path)
    gpu_run.main(["--dry-run"])
    folder = f"gpu/{gpu_run.DRY_MODEL.replace('/', '--')}"
    names = zipfile.ZipFile("results/gpu_summary.zip").namelist()
    for f in ["correctness.json", "benchmark.json", "pareto.md"]:
        assert f"{folder}/{f}" in names
    env = json.loads(Path("results/gpu_env.json").read_text(encoding="utf-8"))
    assert env["dry_run"] and env["failed"] == []
    bench = json.loads((tmp_path / "results" / folder.removeprefix("gpu/") / "benchmark.json")
                       .read_text(encoding="utf-8"))
    assert {r["config"] for r in bench["results"]} == set(gpu_run.DRY_SETUPS)
