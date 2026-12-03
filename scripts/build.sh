#!/usr/bin/env bash
# Run on an aarch64 Linux GPU host with uv, Git, Python 3.12, GCC and CUDA 12.9.
# Usage: CUDA_HOME=/path/to/cuda-12.9 bash build.sh NEW_WORK_DIRECTORY
set -euo pipefail
work=${1:?Specify a new work directory.}
: "${CUDA_HOME:?Set CUDA_HOME to the CUDA 12.9 toolkit root.}"
export CUDA_HOME=$(realpath "$CUDA_HOME")
test "$(uname -m)" = aarch64
"$CUDA_HOME/bin/nvcc" --version | grep 'release 12.9'
mkdir -- "$work"
cd "$work"
work=$PWD
export UV_CACHE_DIR="$work/uv-cache" PIP_CACHE_DIR="$work/pip-cache" TMPDIR="$work/tmp" PYTHONNOUSERSITE=1
mkdir -p "$TMPDIR" wheels
git clone https://github.com/NVlabs/alpamayo2.git official
cd official
git checkout --detach 59776920bbd981f2c989213bba5ee8594e71ed1d
export UV_PROJECT_ENVIRONMENT=.venv
uv venv --python 3.12 .venv
uv sync --locked --dev --no-install-package torch --no-install-package torchvision --no-install-package flash-attn
python="$PWD/.venv/bin/python"
index=https://download.pytorch.org/whl/cu129
uv pip install --python "$python" --no-deps --index-url "$index" 'torch==2.8.0+cu129' 'torchvision==0.23.0'
uv pip install --python "$python" --index-url "$index" 'triton==3.4.0'
uv pip install --python "$python" pip ninja packaging psutil wheel 'setuptools<80' pyarrow
export PATH="$CUDA_HOME/bin:$PWD/.venv/bin:$PATH"
export FLASH_ATTN_CUDA_ARCHS=120 TORCH_CUDA_ARCH_LIST=12.0 FLASH_ATTENTION_FORCE_BUILD=TRUE
export MAX_JOBS=${MAX_JOBS:-3} NVCC_THREADS=${NVCC_THREADS:-2}
cd "$work"
"$python" - <<'PY'
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

with urlopen("https://pypi.org/pypi/flash-attn/2.8.3/json") as response:
    release = json.load(response)
sdist = next(item for item in release["urls"] if item["packagetype"] == "sdist")
with urlopen(sdist["url"]) as response:
    data = response.read()
expected = "1e71dd64a9e0280e0447b8a0c2541bad4bf6ac65bdeaa2f90e51a9e57de0370d"
if hashlib.sha256(data).hexdigest() != expected or sdist["digests"]["sha256"] != expected:
    raise ValueError("Unexpected flash-attn source archive")
Path("flash_attn-2.8.3.tar.gz").write_bytes(data)
PY
"$python" -m pip wheel flash_attn-2.8.3.tar.gz --no-build-isolation --no-deps --no-cache-dir -w wheels -v
"$python" -m pip install --no-deps wheels/*.whl
"$python" -m pip check
"$python" - <<'PY'
import torch, torchvision, flash_attn, flash_attn_2_cuda
assert torch.version.cuda == "12.9" and torchvision.extension._has_ops()
assert torch._C._dispatch_has_kernel_for_dispatch_key("torchvision::nms", "CUDA")
print(torch.__version__, torchvision.__version__, flash_attn.__version__)
PY
printf 'Python environment: %s\n' "$python"
