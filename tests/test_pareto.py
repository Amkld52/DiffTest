"""Tests for scripts/pareto.py: points, noise floor, table and chart output."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from pareto import (
    build_points,
    noise_floor,
    render_markdown,
    render_svg,
    times_floor,
)

from difftest.bench import pareto_front

BENCH = {"model": "m", "runs": 3, "results": [
    {"config": "hf fp32 cuda", "tokens_per_s": 40.0, "tokens_per_s_min": 38.0,
     "tokens_per_s_max": 42.0},
    {"config": "hf fp16 cuda", "tokens_per_s": 50.0, "tokens_per_s_min": 47.0,
     "tokens_per_s_max": 53.0},
    {"config": "hf int4 cuda", "tokens_per_s": 30.0, "tokens_per_s_min": 29.0,
     "tokens_per_s_max": 31.0},
    {"config": "llama.cpp q8 cpu", "tokens_per_s": 55.0, "tokens_per_s_min": 35.0,
     "tokens_per_s_max": 56.0},
]}
CORR = {"model": "m", "reference": "hf fp32 cpu", "results": [
    {"config": "hf fp32 cuda", "mean_kl": 2e-11, "max_kl": 8e-11, "top1": 1.0, "token_match": 1.0},
    {"config": "hf fp16 cuda", "mean_kl": 3e-5, "max_kl": 1e-4, "top1": 1.0, "token_match": 1.0},
    {"config": "hf int4 cuda", "mean_kl": 0.34, "max_kl": 1.0, "top1": 0.7, "token_match": 0.3},
    {"config": "llama.cpp q8 cpu", "mean_kl": 0.03, "max_kl": 0.2, "top1": 0.9, "token_match": 0.6},
    {"config": "onnxruntime fp32 cpu", "mean_kl": 1e-11, "max_kl": 7e-11, "top1": 1.0,
     "token_match": 1.0},  # no benchmark row: left out
]}


def test_points_need_both_speed_and_correctness():
    names = [p["config"] for p in build_points(BENCH, CORR)]
    assert "onnxruntime fp32 cpu" not in names and len(names) == 4


def test_noise_floor_is_the_largest_same_precision_kl():
    assert noise_floor(build_points(BENCH, CORR)) == 2e-11


def test_noise_floor_missing_when_no_same_precision_setup():
    points = [p for p in build_points(BENCH, CORR) if p["config"] != "hf fp32 cuda"]
    assert noise_floor(points) is None


def with_reference():
    """BENCH plus a speed row for the reference (HF fp32 CPU)."""
    bench = {**BENCH, "results": [*BENCH["results"],
             {"config": "hf fp32 cpu", "tokens_per_s": 12.0, "tokens_per_s_min": 11.5,
              "tokens_per_s_max": 12.5}]}
    return build_points(bench, CORR)


def test_benchmarked_reference_is_included_with_kl_zero():
    ref = next(p for p in with_reference() if p["config"] == "hf fp32 cpu")
    assert ref["mean_kl"] == 0.0 and ref["top1"] == 1.0


def test_noise_floor_tolerance_lets_the_faster_equally_correct_setup_win():
    points = with_reference()
    front = {p["config"] for p in pareto_front(points, tolerance=noise_floor(points))}
    # The reference (KL 0) and fp32 GPU (at the floor) are equally correct;
    # fp32 GPU is faster, so the reference is not a best trade-off.
    assert "hf fp32 cuda" in front and "hf fp32 cpu" not in front


def test_chart_draws_the_kl_zero_reference_on_the_bottom_edge():
    points = with_reference()
    svg = render_svg("m", points, pareto_front(points), noise_floor(points))
    ET.fromstring(svg)
    assert "hf fp32 cpu (reference)" in svg


def test_times_floor_wording():
    assert times_floor(0.0, 2e-11) == "reference"
    assert times_floor(3e-11, 2e-11) == "1.5x"
    assert times_floor(2e-5, 2e-11) == "10^6x"
    assert times_floor(1.0, None) == "-"


def test_table_marks_the_best_trade_offs():
    points = build_points(BENCH, CORR)
    front = pareto_front(points)
    # int4 is slower AND less correct than fp16: dominated.
    assert {p["config"] for p in front} == {"llama.cpp q8 cpu", "hf fp16 cuda", "hf fp32 cuda"}
    table = render_markdown("m", "hf fp32 cpu", points, front, noise_floor(points), runs=3)
    int4_row = next(line for line in table.splitlines() if line.startswith("| hf int4"))
    assert int4_row.rstrip().endswith("|  |")  # not marked as a best trade-off
    assert "median over 3 run(s)" in table


def test_chart_is_valid_svg_with_every_setup_labelled():
    points = build_points(BENCH, CORR)
    svg = render_svg("m", points, pareto_front(points), noise_floor(points))
    root = ET.fromstring(svg)  # raises if the XML is malformed
    assert root.tag.endswith("svg")
    for p in points:
        assert p["config"] in svg
    assert "noise floor" in svg and "best trade-offs" in svg


def test_bench_all_csv_has_one_row_per_saved_run(tmp_path, monkeypatch):
    # bench_all.py reads the per-run "raw" list that benchmark.py saves.
    import json

    import bench_all
    monkeypatch.chdir(tmp_path)
    model = {"model": "m", "gguf": "x.gguf"}
    folder = tmp_path / "results" / "m"
    folder.mkdir(parents=True)
    run = {"load_s": 1.0, "latency_ms": 5.0, "new_tokens": 32,
           "peak_ram_mb": 100, "peak_gpu_mb": None}
    raw = [{**run, "config": "llama.cpp q8 cpu", "tokens_per_s": t, "run": i + 1}
           for i, t in enumerate([35.0, 55.0, 56.0])]
    (folder / "benchmark.json").write_text(json.dumps({**BENCH, "raw": raw}))
    (folder / "correctness.json").write_text(json.dumps(CORR))
    rows = bench_all.csv_rows(model)
    assert [r["run"] for r in rows] == [1, 2, 3]
    assert all(r["mean_kl"] == 0.03 and r["stack"] == "llamacpp" for r in rows)
    assert set(rows[0]) == set(bench_all.CSV_FIELDS)


def test_table_shows_confidence_intervals_when_present():
    corr = {**CORR, "results": [{**r, "mean_kl_ci": [0.02, 0.04], "top1_ci": [0.8, 1.0]}
                                if r["config"] == "llama.cpp q8 cpu" else r
                                for r in CORR["results"]]}
    points = build_points(BENCH, corr)
    md = render_markdown("m", "hf fp32 cpu", points, [], None, 3)
    assert "3.00e-02 [2.00e-02, 4.00e-02]" in md and "0.90 [0.80, 1.00]" in md
    assert "95% bootstrap" in md
    # Without intervals the table looks exactly as before.
    assert "bootstrap" not in render_markdown("m", "r", build_points(BENCH, CORR), [], None, 3)


def test_bench_file_option_reads_the_usual_correctness_file(tmp_path, monkeypatch):
    # --bench-file changed the correctness file name too (it looked for
    # correctness-extended-variants.json). Only the outputs get the extra tag.
    import json

    import pareto
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "results" / "m"
    folder.mkdir(parents=True)
    (folder / "benchmark-variants.json").write_text(json.dumps(BENCH))
    (folder / "correctness-extended.json").write_text(json.dumps(CORR))
    monkeypatch.setattr("sys.argv", ["pareto.py", "--model", "m", "--prompt-set", "extended",
                                     "--bench-file", "benchmark-variants.json"])
    pareto.main()
    assert (folder / "pareto-extended-variants.md").exists()
    assert (folder / "pareto-extended-variants.svg").exists()
    assert not (folder / "pareto-extended.md").exists()   # default outputs untouched


def test_official_qwen_files_are_drawn_but_left_out_of_the_front(monkeypatch):
    import benchmark as b
    from pareto import front_of
    monkeypatch.setattr(b, "MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    bench = {"model": b.MODEL, "runs": 5, "results": [
        {"config": "hf fp32 cpu", "tokens_per_s": 10.0},
        {"config": "llama.cpp q8 cpu", "tokens_per_s": 50.0},           # official
        {"config": "llama.cpp q8 selfconv cpu", "tokens_per_s": 40.0}]}
    corr = {"model": b.MODEL, "reference": "hf fp32 cpu", "results": [
        {"config": "llama.cpp q8 cpu", "mean_kl": 1e-3, "max_kl": 1e-2, "top1": 0.99,
         "token_match": 0.9},
        {"config": "llama.cpp q8 selfconv cpu", "mean_kl": 4e-3, "max_kl": 1e-2, "top1": 0.97,
         "token_match": 0.8}]}
    points = build_points(bench, corr)
    front = {p["config"] for p in front_of(points, None)}
    # Faster and more correct, but different weights: it must not be on the front.
    assert front == {"hf fp32 cpu", "llama.cpp q8 selfconv cpu"}
    table = render_markdown(b.MODEL, "hf fp32 cpu", points, front_of(points, None), None, 5)
    assert "left out (different weights)" in table and "take no part" in table
    svg = render_svg(b.MODEL, points, front_of(points, None), None)
    ET.fromstring(svg)  # valid XML: no element with two class attributes
    assert 'class="f-surface k-muted"' in svg and "not in the front" in svg
