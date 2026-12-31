# CPU-only image that runs the DiffTest test suite with pinned versions.
# Build: docker build -t difftest .
# Run:   docker run --rm difftest
# Exact Python version (not just "3.12") so the base never changes under us.
FROM python:3.12.16-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Build llama.cpp for a generic x86-64 CPU, not just the machine that
    # builds the image, so the image also runs on other computers.
    CMAKE_ARGS="-DGGML_NATIVE=OFF"

# llama-cpp-python is compiled from source, so it needs a C/C++ compiler.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the pinned libraries first. Docker caches this slow step, so
# editing our own code later does not reinstall torch.
COPY requirements.txt ./
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

# Then our own package. --no-deps: everything it needs is already pinned above.
COPY pyproject.toml ./
COPY difftest/ difftest/
COPY tests/ tests/
# Some tests import helpers from scripts/ (recommend, pareto, correctness).
COPY scripts/ scripts/
# The worked example (tests/test_example.py runs it too).
COPY examples/ examples/
RUN pip install --no-deps .

CMD ["pytest", "-q"]
