# Alpamayo 2 Super on DGX Spark (ARM CPU + Blackwell GPU)

NVIDIA's 34B autonomous-driving model, [Alpamayo 2 Super](https://huggingface.co/nvidia/Alpamayo2-Super), failed to install on our DGX Spark using the official locked setup. This repository records where it stops, how to fix it, and how far FP8 and FP4 on the Blackwell GPU take a single DGX Spark: **12.80 s → 8.85 s** per inference.

![BF16 vs FP8 prefill + FP4 decode on the same AV2 left-turn log, replayed in real time](figures/replay.gif)

*Left: official BF16. Right: FP8 prefill + FP4 decode. Each trajectory and reasoning text appears at the moment its inference actually finished. Source frames: Argoverse 2 Sensor Dataset, © 2021 Argo AI, LLC. This clip is provided under CC BY-NC-SA 4.0.*

## The problem

On DGX Spark (aarch64), the [official setup](https://github.com/NVlabs/alpamayo2/blob/59776920bbd981f2c989213bba5ee8594e71ed1d/README.md#setup) stops while building FlashAttention:

```text
torch.__version__ = 2.8.0+cpu
OSError: CUDA_HOME environment variable is not set. Please set it to your CUDA install root.
```

Setting `CUDA_HOME` does not help. The first line is the real cause:

- On Linux aarch64, the official lock file resolves `torch==2.8.0` to the PyPI wheel, which is a **CPU-only build**.
- A CPU-only PyTorch never looks for the CUDA Toolkit when it builds an extension, so FlashAttention reports a missing `CUDA_HOME` even when the Toolkit and `nvcc` are in place.

This is a CPU-architecture problem, not a GPU problem. The same lock file should produce the same result on other ARM CPU + Blackwell systems such as GB200 and GB300 (not tested on those machines).

## The fix

Keep the official lock for everything except three packages, then install CUDA builds of those three.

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

The same steps are in [scripts/build.sh](scripts/build.sh), a tidied version of the commands recorded during that build.

From an empty directory to working imports took about 25 minutes on DGX Spark; 23 of them are the FlashAttention build. An inference on an AV2 scene then returned a reasoning text and a 64-point trajectory.

Details, the four pitfalls we hit, and how to get a CUDA 12.9 toolchain without replacing the host's CUDA 13: [docs/setup-arm64.md](docs/setup-arm64.md).

## Results

![Per-stage time for three configurations](figures/fig1_stages.png)

| Configuration | Time per inference (median) | Trajectory shift from BF16 (median / p90) | Error vs. recorded drive (median) |
|---|---:|---:|---:|
| BF16 (official weights) | 12.80 s | — | 3.42 m |
| FP4 decode | 9.89 s | 5.8 cm / 32.7 cm | 3.44 m |
| FP8 prefill + FP4 decode | **8.85 s** | **8.7 cm / 37.8 cm** | **3.43 m** |

264 matched conditions from 17 Argoverse 2 validation logs. Time runs from rendering the camera images to the trajectory arriving on the CPU, with the model already loaded.

- **Prefill is compute-bound.** About 4,600 prompt tokens go through 64 layers at once. Moving the MLP matrix products to FP8 takes prefill from 5.76 s to 4.86 s.
- **Decode is memory-bandwidth-bound.** The seven BF16 language projections contain 62.4 GB of weights. At 283 ms per step, their size implies an effective read rate of about 220 GB/s. A custom FP4 CUDA kernel built for GB10 brings a step down to 100.5 ms.
- **The output barely moves.** A median shift of 8.7 cm is 3.5% of the spread between two BF16 runs that differ only in their random seeds (median 2.49 m).

Even at 8.85 s, a result arrives later than the 6.4 s horizon it predicts. On one DGX Spark, Super is a tool for offline evaluation and labeling, not for a moving vehicle.

More: [docs/performance.md](docs/performance.md) · [docs/quality.md](docs/quality.md) · [docs/operations.md](docs/operations.md)

## Does this apply to GB200 / GB300?

| Item | Common to ARM CPU + Blackwell | Specific to GB10 |
|---|:---:|:---:|
| Official lock resolves PyTorch to a CPU-only build | ✓ (any Linux aarch64) | |
| FlashAttention must be built against a CUDA PyTorch | ✓ | |
| GPU access from a Kubernetes Pod | ✓ | |
| PyTorch 2.8.0 warning about the supported capability range | | ✓ (compute capability 12.1) |
| FP4 kernel build target (`sm_121a`) | | ✓ |
| Weight reads limited by unified-memory bandwidth | | ✓ |

[Compute capability](https://developer.nvidia.com/cuda/gpus) is 12.1 for GB10, 10.3 for GB300 and 10.0 for GB200. The wheel-selection issue may carry over. The FlashAttention build target must match the GPU. The FP4 kernel must be rebuilt per target, and the time breakdown must be measured again because the memory system is different. None of this was run on GB200 or GB300.

## What is in this repository

| Path | Contents |
|---|---|
| [docs/setup-arm64.md](docs/setup-arm64.md) | Symptom, cause, fix, pitfalls, and verification on GB10 |
| [docs/performance.md](docs/performance.md) | Time breakdown, FP8 prefill, FP4 decode kernel, memory layout, eight configurations |
| [docs/quality.md](docs/quality.md) | 264-condition comparison, seed-to-seed spread, stopped-vehicle scenes |
| [docs/operations.md](docs/operations.md) | Kubernetes Pod setup, real-time replay, thermal behavior |
| `scripts/build.sh` | Builds the environment from an empty directory (CUDA PyTorch, torchvision, FlashAttention from source) |
| `scripts/smoke_av2.py` | Runs one BF16 forecast on an Argoverse 2 log; uses the `av2_*.py` input adapter next to it |
| `scripts/make_figs.py` | Renders the three charts from `data/` |
| `figures/` | Charts, the largest-shift figure and the replay clip (GIF and MP4) |
| `data/` | CSV files behind the charts |

The FP4 kernel source lives in the companion repository for the 2B model: [alpamayo2-edge-dgx-spark](https://github.com/nabe2030/alpamayo2-edge-dgx-spark).

## Tested versions

| Component | Version |
|---|---|
| Hardware | DGX Spark, ARM CPU (aarch64), NVIDIA GB10, 128 GB unified memory |
| OS | DGX OS 7.6.0 (Ubuntu 24.04.5 LTS), NVIDIA driver 580.178.04 |
| Kubernetes | v1.35.7, NVIDIA device plugin v0.19.3 |
| Container | `python:3.12-slim` (arm64) |
| Python packages | PyTorch 2.8.0+cu129, Transformers 4.57.1, FlashAttention 2.8.3 |
| Official code | [NVlabs/alpamayo2](https://github.com/NVlabs/alpamayo2) `5977692` |
| Model | [nvidia/Alpamayo2-Super](https://huggingface.co/nvidia/Alpamayo2-Super) `0055469` (BF16, about 72 GB in 15 shards) |

NGC PyTorch containers, NIM and TensorRT were not used. All numbers come from the configuration above.

## Scope and limitations

- **GB200 / GB300.** The wheel selection may carry over; the FlashAttention architecture flags need to match the GPU. The FP4 kernel needs a rebuild.
- **Driving accuracy.** Measured without a navigation instruction, with approximate virtual cameras, on 17 logs. The error against the recorded drive is not comparable with numbers from other setups; what matters here is that the three configurations are nearly equal.
- **Other runtimes.** No comparison with NGC containers, NIM (including NVIDIA's own FP8 weights and speculative decoding) or TensorRT.

## Dataset and license

NVIDIA's dataset for Alpamayo 2 restricts the publication of benchmark results under its license agreement, so every table, chart and clip here is based on the [Argoverse 2 Sensor Dataset](https://www.argoverse.org/av2.html) (© 2021 Argo AI, LLC), adapted to the model's input format. Outputs and measurements from NVIDIA's dataset were used for smoke tests only and are not included.

- Code in this repository: [Apache-2.0](LICENSE)
- Figures, the replay clip and CSV files derived from Argoverse 2: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) — see [LICENSE-DATA.md](LICENSE-DATA.md)
- Alpamayo 2 Super weights and code belong to NVIDIA under their own licenses.

Wilson et al., "Argoverse 2: Next Generation Datasets for Self-Driving Perception and Forecasting," NeurIPS Datasets and Benchmarks, 2021.

## Related

- [alpamayo2-edge-dgx-spark](https://github.com/nabe2030/alpamayo2-edge-dgx-spark) — the 2B Edge model on the same machine, including the FP4 kernel
- Articles in Japanese on Qiita: [Super on DGX Spark](https://qiita.com/nabe2030/items/2016e5f75059d147dd74) · [Edge, part 1](https://qiita.com/nabe2030/items/f220eb860dda549e966d) · [Edge, part 2](https://qiita.com/nabe2030/items/6b71bfbfd04b06599240)
