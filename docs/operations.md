# Operations: Kubernetes Pod, real-time replay, thermal behavior

## Running in a Kubernetes Pod

The measurements were taken with DGX Spark joined to a Kubernetes cluster as a GPU worker, inside a Pod. A GB200 or GB300 cluster should look the same, so only the essentials are listed.

- Use the host's NVIDIA driver and the NVIDIA Container Toolkit, and register the NVIDIA runtime with the container runtime (containerd).
- Run the NVIDIA device plugin as a DaemonSet so that the node advertises one `nvidia.com/gpu`.
- The Job uses an arm64 image (`python:3.12-slim`) and requests `resources.limits["nvidia.com/gpu"]=1`.

Two things have to be checked separately: **the host driver is visible inside the container**, and **the PyTorch inside the container is a CUDA build**. Either one alone is not enough. A preflight Pod that lists the GPU name and does a CUDA memory round trip covers both.

Versions used: Kubernetes v1.35.7, NVIDIA device plugin v0.19.3.

## Real-time replay

The clip in the README was produced this way. Four logs (straight, left turn, right turn, stopped) were replayed twice each. Whenever an inference finishes, the next one starts from the newest input available at that moment on a 10 Hz clock. Each clip is about 13.8 s long.

| Configuration | Forecasts returned during playback (8 clips) | Including those returned after the clip ended | Input age when the result arrives (median) |
|---|---:|---:|---:|
| BF16 | 7 | 15 | 12.60 s |
| FP4 decode | 8 | 16 | 9.63 s |
| FP8 prefill + FP4 decode | 8 | 16 | 8.53 s |

The clips are short, so the count differs by only one. The age of the input behind each answer improves by about 4 s. It still exceeds the 6.4 s forecast horizon: by the time a result arrives, the interval it predicts has already passed. On one DGX Spark, Super is suited to checking outputs offline and producing labels, not to decisions in a moving vehicle.

Three of the four replay logs overlap the logs used to calibrate FP4. This experiment is about response time and update count. Accuracy comparisons use the 17 independent logs in [quality.md](quality.md).

## Sustained load and temperature

The GPU temperature and seven surrounding sensors were read every 2 s. If any reading reached 85 °C, the next task waited until 180 s had passed since the last hot reading and every sensor was below 85 °C.

- With the GPU itself at 70 °C, two surrounding sensors (near the SoC and the GPU) reached 86.2 °C. **Watching only the GPU temperature misses this.**
- Peak values over the whole run: GPU 75 °C, surrounding sensors 87.0 °C.
- The gate held the next task 30 times, 86.6 minutes in total.

The inference times in this repository are per-inference execution times and do not include waiting between tasks. None of the 24 replay runs overlapped a hold.
