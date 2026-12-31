"""Tests for the `difftest` command (difftest/cli.py).

The scripts are not run: run_script is replaced by a recorder, so these tests
check which commands the CLI would run, and its error messages.
"""
import pytest

from difftest import cli


@pytest.fixture
def calls(monkeypatch):
    recorded = []
    monkeypatch.setattr(cli, "run_script", lambda name, *args: recorded.append((name, args)))
    return recorded


def run(argv):
    cli.main(argv)


def test_compare_collects_each_setup_then_scores(calls, tmp_path):
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"x")
    run(["compare", "--model", "m/x", "--gguf", str(gguf),
         "--setups", "llama.cpp q8 cpu,onnxruntime fp32 cpu", "--prompt-set", "extended"])
    names = [name for name, _ in calls]
    assert names == ["collect_runs.py"] * 3 + ["correctness.py"]
    # The reference is added first, since everything is scored against it.
    assert calls[0][1][-1] == "hf fp32 cpu"
    assert "extended" in calls[-1][1] and "m/x" in calls[-1][1]


def test_bench_passes_setups_and_runs(calls):
    run(["bench", "--setups", "hf fp32 cpu", "--runs", "2"])
    name, args = calls[0]
    assert name == "benchmark.py"
    assert args[args.index("--runs") + 1] == "2"
    assert args[args.index("--only") + 1] == "hf fp32 cpu"


def test_recommend_needs_both_limits(calls, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run(["recommend", "--max-mean-kl", "0.05"])
    assert exit_info.value.code == 2
    assert "needs --max-mean-kl and --min-top1" in capsys.readouterr().err
    assert calls == []


def test_config_file_fills_options_and_command_line_wins(calls, tmp_path):
    config = tmp_path / "difftest.toml"
    config.write_text('model = "from/config"\nmax_mean_kl = 0.01\nmin-top1 = 0.9\n'
                      'prompt_set = "extended"\n')
    run(["--config", str(config), "recommend", "--min-top1", "0.5"])
    args = calls[0][1]
    assert args[args.index("--model") + 1] == "from/config"
    assert args[args.index("--max-mean-kl") + 1] == "0.01"
    assert args[args.index("--min-top1") + 1] == "0.5"      # command line wins
    assert args[args.index("--prompt-set") + 1] == "extended"


@pytest.mark.parametrize("argv, message", [
    (["compare", "--gguf", "missing.gguf", "--setups", "llama.cpp q8 cpu"], "GGUF file not found"),
    (["compare", "--setups", "hf fp99 cpu"], "unknown setup"),
    (["--config", "missing.toml", "bench"], "config file not found"),
])
def test_clear_errors(calls, capsys, argv, message):
    with pytest.raises(SystemExit) as exit_info:
        run(argv)
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
    assert calls == []


def test_gpu_setup_without_gpu_is_refused(calls, capsys, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit):
        run(["compare", "--setups", "hf int4 cuda"])
    assert "no CUDA GPU here" in capsys.readouterr().err


def test_invalid_config_toml(tmp_path, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text("model = \n")
    with pytest.raises(SystemExit):
        run(["--config", str(bad), "bench"])
    assert "not valid TOML" in capsys.readouterr().err


def test_scripts_are_found():
    assert (cli.scripts_dir() / "collect_runs.py").exists()


def test_help_lists_every_command(capsys):
    with pytest.raises(SystemExit):
        run(["--help"])
    out = capsys.readouterr().out
    for command in ["compare", "bench", "recommend", "reproduce"]:
        assert command in out


def test_missing_variant_gguf_is_reported(calls, capsys):
    with pytest.raises(SystemExit):
        run(["compare", "--model", "Qwen/Qwen2.5-1.5B-Instruct", "--setups", "llama.cpp q6_k cpu"])
    assert "no GGUF file for llama.cpp q6_k cpu" in capsys.readouterr().err
