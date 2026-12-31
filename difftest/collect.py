"""Run once, analyse many times: save what a runner produces, in one format.

`collect()` runs one loaded runner over a list of prompts and writes a run
folder:

    <out_dir>/
      run.json          what produced this run: stack, model, exact model
                        version, precision, decoding settings, library
                        versions, machine
      p001.json         one record per prompt, in the format of
      p001_logits.npy   docs/interface.md, plus the prompt text and the path
      p001_acts.npz     of the activations file
      ...

`load_run()` reads it back. Analyses (metrics, thresholds, layer bisection,
reports) can then work from saved runs without loading any model again, and
anyone can see exactly what a result came from.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import platform
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import numpy as np

from difftest.runners.base import BaseRunner

FORMAT_VERSION = 1  # bump when the saved layout changes
LIBRARIES = ["numpy", "torch", "transformers", "llama_cpp_python", "onnxruntime"]


@dataclass
class Prompt:
    prompt_id: str  # short and stable, used in file names, e.g. "p001"
    text: str
    category: str = ""


@dataclass
class Record:
    """One prompt's saved output. Arrays are read from disk when first used."""

    prompt_id: str
    category: str
    prompt: str
    text: str
    token_ids: list[int]
    logits_path: Path
    activations_path: Path | None

    @property
    def logits(self) -> np.ndarray:
        return np.load(self.logits_path)

    @property
    def activations(self) -> dict[int, np.ndarray]:
        if self.activations_path is None:
            return {}
        with np.load(self.activations_path) as data:
            # Saved as "layer_0", "layer_1", ...; give back {0: ..., 1: ...}.
            return {int(k.split("_")[1]): data[k] for k in data.files}


@dataclass
class Run:
    info: dict  # the contents of run.json
    records: list[Record]

    def by_id(self) -> dict[str, Record]:
        return {r.prompt_id: r for r in self.records}


def prompts_from(pairs: list[tuple[str, str]]) -> list[Prompt]:
    """Turn [(category, text), ...] into Prompts with ids p001, p002, ..."""
    return [Prompt(f"p{i + 1:03d}", text, category)
            for i, (category, text) in enumerate(pairs)]


def collect(runner: BaseRunner, prompts: list[Prompt], out_dir: str | Path, *,
            model: str, precision: str, device: str = "cpu",
            model_version: str | None = None, max_new_tokens: int = 16,
            activations: bool = True) -> Run:
    """Run `runner` (already loaded) on every prompt and save the results.

    model:          the name or file the runner was loaded from
    model_version:  exact version of the weights (a Hub commit id, or a file
                    hash from file_sha256); recorded so results can be traced
    activations:    False skips them (runners without activations, or to
                    save disk space)
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = [p.prompt_id for p in prompts]
    if len(set(ids)) != len(ids):
        raise ValueError("prompt ids must be unique")

    meta = {"device": device, "max_new_tokens": max_new_tokens,
            "decoding": "greedy, no repetition penalty, stop token excluded",
            "libraries": _library_versions(), "machine": _machine()}
    info = {"format_version": FORMAT_VERSION, "stack": runner.name,
            "model": model, "model_version": model_version,
            "precision": precision, "prompts": len(prompts), "prompt_ids": ids,
            "created": datetime.datetime.now(datetime.timezone.utc).isoformat(
                timespec="seconds"),
            "meta": meta}

    # Generate one prompt at a time, like the runners themselves do.
    generations = runner.generate([p.text for p in prompts],
                                  max_new_tokens=max_new_tokens)
    for prompt, gen in zip(prompts, generations):
        logits_path = out / f"{prompt.prompt_id}_logits.npy"
        np.save(logits_path, runner.get_logits(prompt.text))
        acts_path = None
        if activations:
            acts_path = out / f"{prompt.prompt_id}_acts.npz"
            acts = runner.get_activations(prompt.text)
            np.savez(acts_path, **{f"layer_{i}": v for i, v in acts.items()})
        # Same fields as the result record in docs/interface.md, plus the
        # prompt text and the activations file. Paths are relative to the
        # run folder, so the folder can be moved or shared as a whole.
        record = {"prompt_id": prompt.prompt_id, "category": prompt.category,
                  "stack": runner.name, "model": model, "precision": precision,
                  "prompt": prompt.text, "text": gen.text,
                  "token_ids": gen.token_ids, "logits_path": logits_path.name,
                  "activations_path": acts_path.name if acts_path else None,
                  "meta": {"device": device}}
        (out / f"{prompt.prompt_id}.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    # run.json is written last: a folder without it is an unfinished run.
    (out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return load_run(out)


def load_run(run_dir: str | Path) -> Run:
    """Read a run folder written by collect()."""
    run_dir = Path(run_dir)
    info_path = run_dir / "run.json"
    if not info_path.exists():
        raise FileNotFoundError(f"{run_dir} has no run.json (missing or unfinished run)")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{run_dir}: format version {info.get('format_version')}, "
                         f"this code reads {FORMAT_VERSION}")
    records = []
    for prompt_id in info["prompt_ids"]:  # same order as when collected
        path = run_dir / f"{prompt_id}.json"
        if not path.exists():
            raise ValueError(f"{run_dir}: record {path.name} is missing")
        r = json.loads(path.read_text(encoding="utf-8"))
        records.append(Record(
            prompt_id=r["prompt_id"], category=r["category"], prompt=r["prompt"],
            text=r["text"], token_ids=r["token_ids"],
            logits_path=run_dir / r["logits_path"],
            activations_path=(run_dir / r["activations_path"]
                              if r["activations_path"] else None)))
    return Run(info, records)


def hub_commit(model_id: str, revision: str | None = None) -> str:
    """The exact Hub commit behind a revision ("main", a tag or a commit).
    Downloading one small file gives .../snapshots/<commit>/config.json; this
    also works offline when the model is already in the local cache."""
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(model_id, "config.json", revision=revision)).parent.name


def file_sha256(path: str | Path) -> str:
    """Fingerprint of a file (e.g. a GGUF model), read in 1 MB pieces."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _library_versions() -> dict[str, str | None]:
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _machine() -> dict:
    info = {"python": platform.python_version(), "os": platform.platform(),
            "cpu": platform.processor() or platform.machine(), "gpu": None}
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
    except ImportError:
        pass
    return info
