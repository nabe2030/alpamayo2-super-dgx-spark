# Setup on an ARM CPU: symptom, cause, fix

The official Alpamayo 2 Super setup assumes an environment where `pip` and `uv` resolve PyTorch to a CUDA build. On an ARM CPU (Linux aarch64) with PyTorch 2.8.0 they do not. This page walks through what happens on DGX Spark and how to get from an empty directory to a working inference.

## Symptom: FlashAttention fails to build

The [official README](https://github.com/NVlabs/alpamayo2/blob/59776920bbd981f2c989213bba5ee8594e71ed1d/README.md#setup) asks for:

```bash
export UV_PROJECT_ENVIRONMENT=.venv
uv sync --locked --dev
```

In a new working directory on DGX Spark this stops at the FlashAttention 2.8.3 wheel build. The two lines that matter in the build log:

```text
torch.__version__ = 2.8.0+cpu
OSError: CUDA_HOME environment variable is not set. Please set it to your CUDA install root.
```

The message points at an environment variable, but fixing the variable changes nothing. We tried three conditions:

| Condition | Result |
|---|---|
| Official steps as written (`nvcc` not on `PATH`) | FlashAttention build fails; installed PyTorch is `2.8.0+cpu` |
| CUDA Toolkit 13.0 on `PATH`, `CUDA_HOME` set | Same failure |
| A separate empty environment with the 12.x Toolkit the README asks for (CUDA Toolkit 12.9, `nvcc` 12.9.86), `CUDA_HOME` set | Same failure; `torch.version.cuda` is `None` |

## Cause: PyTorch resolves to a CPU-only build

The cause is the first line of the log, `torch 2.8.0+cpu`.

For Linux aarch64, the official lock file selects the PyPI wheel `torch-2.8.0-cp312-cp312-manylinux_2_28_aarch64.whl`. That wheel is a CPU-only build. A CPU-only PyTorch does not search for the CUDA Toolkit when it builds an extension: `torch/utils/cpp_extension.py` only looks for it when PyTorch itself was built with CUDA. FlashAttention therefore sees no `CUDA_HOME` regardless of how the shell is configured.

This is not specific to DGX Spark. The PyTorch blog describes the same trap on aarch64 Linux, where a plain `pip install torch` pulls a CPU wheel from PyPI, and notes that CUDA-enabled aarch64 wheels arrive on PyPI starting with PyTorch 2.11. Alpamayo 2 Super pins 2.8.0. See [vLLM and PyTorch on aarch64](https://pytorch.org/blog/vllm-and-pytorch-work-together-to-improve-the-developer-experience-on-aarch64/).

## Fix: swap three packages for CUDA builds

Take PyTorch, torchvision and FlashAttention out of the official lock and install CUDA builds instead. Everything else stays as locked.

```bash
git clone https://github.com/NVlabs/alpamayo2.git official && cd official
git checkout --detach 59776920bbd981f2c989213bba5ee8594e71ed1d
export UV_PROJECT_ENVIRONMENT=.venv
uv venv --python /usr/bin/python3.12 .venv

# 1) Sync the official lock, minus the three CUDA-dependent packages
uv sync --locked --dev --no-install-package torch \
  --no-install-package torchvision --no-install-package flash-attn

# 2) Install CUDA builds from the PyTorch cu129 index
P="$PWD/.venv/bin/python"
INDEX=https://download.pytorch.org/whl/cu129
uv pip install --python "$P" --index-url "$INDEX" --no-deps \
  'torch==2.8.0+cu129' 'torchvision==0.23.0'
uv pip install --python "$P" --index-url "$INDEX" 'triton==3.4.0'
uv pip install --python "$P" pip ninja packaging psutil wheel 'setuptools<80' pyarrow

# 3) Build FlashAttention 2.8.3 from source against that PyTorch
export CUDA_HOME=/path/to/cuda-12.9.1          # a toolkit with nvcc 12.9
export PATH="$CUDA_HOME/bin:$PWD/.venv/bin:$PATH"
export FLASH_ATTN_CUDA_ARCHS=120 TORCH_CUDA_ARCH_LIST=12.0
export FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=3 NVCC_THREADS=2
"$P" -m pip download --no-binary=flash-attn --no-deps --no-build-isolation 'flash-attn==2.8.3'
echo '1e71dd64a9e0280e0447b8a0c2541bad4bf6ac65bdeaa2f90e51a9e57de0370d  flash_attn-2.8.3.tar.gz' | sha256sum -c -
"$P" -m pip wheel flash_attn-2.8.3.tar.gz --no-build-isolation \
  --no-deps --no-cache-dir -w wheels -v
"$P" -m pip install --no-deps wheels/*.whl
"$P" -m pip check                               # No broken requirements found.
```

`flash_attn-2.8.3.tar.gz` is the source distribution from PyPI.

### Time

From an empty directory to working imports: about 24 min 38 s.

| Step | Time |
|---|---:|
| Sync the official lock without the three packages | 4 s |
| Download and install CUDA PyTorch and torchvision | 68 s |
| Build FlashAttention from source | 23 min 23 s |
| Everything else | a few seconds |

In this environment, one inference on an AV2 straight-driving scene returned the reasoning text "Keep lane since the road ahead is clear." and a 64-point trajectory. This check ran directly on the DGX Spark host. The timings elsewhere in this repository were measured in a Kubernetes Pod ([operations.md](operations.md)).

### Four pitfalls

- **The torchvision file name has no `+cu129`.** Even from the cu129 index, the wheel is named `torchvision-0.23.0-...aarch64.whl`. To confirm it is a CUDA build, check `torch.ops.torchvision._cuda_version()` (12090 here).
- **Triton goes missing.** Because PyTorch is installed with `--no-deps`, `pip check` reports that Triton is absent. PyPI has no aarch64 wheel for Triton 3.4.0; the PyTorch cu129 index does.
- **Install CUDA PyTorch before building FlashAttention.** Use `--no-build-isolation` so the build sees that PyTorch, and set `FLASH_ATTENTION_FORCE_BUILD=TRUE`.
- **You do not need to replace the host's CUDA.** On this DGX Spark `/usr/local/cuda` is 13.0. We unpacked a 12.9.1 toolchain into a separate directory and pointed `CUDA_HOME` at it. The archives come from the `linux-sbsa` entries of NVIDIA's [redistributable manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.9.1.json): `cuda_nvcc`, `cuda_cudart`, `cuda_cccl`, `libcublas`, `libcusparse`, `libcusolver`, `libcurand`, `cuda_nvtx` and `cuda_profiler_api`.

Two more notes:

- Running `uv sync --locked` again without the `--no-install-package` flags re-resolves the three packages and puts the CPU build back.
- FlashAttention is built for `sm_120`. Code for compute capability 12.0 runs on 12.1, the same major version with a higher minor. This is unrelated to the FP4 kernel in [performance.md](performance.md), which targets `sm_121a`.

## Verification on GB10

With the CUDA build in place, PyTorch 2.8.0 prints a warning: it lists its supported range as compute capability 8.0–12.0, and GB10 reports 12.1. (That 12.1 is the GPU's capability number; the 12.9 in `cu129` and `nvcc` is the CUDA version.)

Because of the warning, we checked from small operations upward:

1. A tensor round trip between CPU and GPU inside the Pod.
2. BF16 inference on an AV2 input returning reasoning text and a finite 64-point trajectory.
3. FP8 matrix products and FP4 decoding on the real input shapes of Super.

We also separated "which library is installed" from "which operator actually ran". In a profile of the language prefill, PyTorch's SDPA called `aten::_scaled_dot_product_flash_attention`. Having the external `flash-attn` package installed does not by itself show that the extension handled that region.

Only the paths exercised here were verified. This is not a guarantee for every operator, nor a stability comparison with x86.

## Other Blackwell systems (GB200 / GB300)

| Item | Common to ARM CPU + Blackwell | Specific to GB10 |
|---|:---:|:---:|
| Official lock resolves PyTorch to a CPU-only build | ✓ (any Linux aarch64) | |
| FlashAttention must be built against a CUDA PyTorch | ✓ | |
| GPU access from a Kubernetes Pod | ✓ | |
| PyTorch 2.8.0 warning about the supported capability range | | ✓ (compute capability 12.1) |
| FP4 kernel build target (`sm_121a`) | | ✓ |
| Weight reads limited by unified-memory bandwidth | | ✓ |

NVIDIA lists [compute capability](https://developer.nvidia.com/cuda/gpus) 12.1 for GB10, 10.3 for GB300 and 10.0 for GB200. The wheel selection may carry over; select FlashAttention architecture flags supported by the target GPU and toolchain. The FP4 kernel has to be rebuilt for each target, and because the memory system differs, the time breakdown has to be measured again. We have not run anything on GB200 or GB300.
