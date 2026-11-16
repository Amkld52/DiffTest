import pytest

# CI does not install torch/transformers, so skip this file there instead of failing.
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from difftest.runners.hf import HFRunner


@pytest.mark.parametrize("precision", ["int8", "int4"])
def test_quantized_without_gpu_gives_clear_error(monkeypatch, precision):
    # Pretend the machine has no CUDA GPU, even if it does.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    # The check runs before any download, so a fake model name is fine.
    with pytest.raises(RuntimeError, match="needs a CUDA GPU"):
        HFRunner().load("fake/model", precision=precision)


@pytest.mark.parametrize("precision", ["int8", "int4"])
def test_quantized_on_cpu_device_gives_clear_error(precision):
    # Asking for CPU explicitly must also fail, even on a GPU machine.
    with pytest.raises(RuntimeError, match="needs a CUDA GPU"):
        HFRunner().load("fake/model", precision=precision, device="cpu")
