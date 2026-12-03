# CUDA kernel tuning for the Blackwell GPU: FP8 and FP4

Once the model runs, the question is where the time goes on GB10 and which precision helps where. Prefill uses the FP8 matrix product that PyTorch already provides. Decode uses a custom FP4 kernel built for GB10.

## Time breakdown: almost half of 12.80 s is prefill

![Per-stage time for three configurations](../figures/fig1_stages.png)

The input is 24 images (6 camera views × the 4 most recent timestamps) plus the ego-motion history. The prompt is about 4,600 tokens.

| Stage (median of 264 conditions, s) | BF16 | FP4 decode | FP8 prefill + FP4 decode |
|---|---:|---:|---:|
| Input prep (AV2 re-rendering, preprocessing, transfer to GPU) | 0.39 | 0.39 | 0.40 |
| Prefill (language model body) | 5.76 | 5.76 | 4.86 |
| Reasoning decode (language model body, median 15 tokens) | 4.25 | 1.51 | 1.51 |
| Vision encoder, trajectory expert, other | 2.10 | 2.09 | 2.07 |
| Total | **12.80** | **9.89** | **8.85** |

Time runs from re-rendering the images to the 64-point trajectory arriving on the CPU. The model is already loaded (loading takes about 6.5 minutes). The last stage is the total minus the three above. In a separate BF16 profile, the vision encoder took about 0.75 s and the 10 diffusion steps of the trajectory expert about 1.16 s.

One inefficiency carried over from the 2B Edge model: the official code reloads the image processor on every inference. Reusing it leaves the output bit-identical and saves 0.48–0.76 s. All three columns above already reuse the processor.

## Prefill in FP8: the MLP matrix products

Prefill pushes about 4,600 tokens through the 64 layers of the language model in one pass. These are large matrix products, so this stage is bound by compute speed. Of the 5.80 s in BF16:

| Prefill breakdown (BF16) | s |
|---|---:|
| MLP matrix products (gate, up, down projections) | 3.22 (56%) |
| Attention projections (Q, K, V, O) | 0.78 |
| Attention core | 0.29 |
| Other (normalization, rotary embedding, KV cache updates, …) | 1.51 |

We moved the largest group, the three MLP projections, to FP8. Weights are stored in FP8 ahead of time; activations are converted to FP8 on the fly; the product uses PyTorch's `torch._scaled_mm`; the output goes back to BF16. Both weights and activations use one scale per tensor, with no calibration.

Measured on a single gate projection (4,579 tokens × 5,120 → 25,600): 13.98 ms in BF16, 5.89 ms for the FP8 product alone, and **7.80 ms including the activation conversion**. The product itself is 2.4× faster, but the conversion adds to it. Across the whole prefill: 5.76 s → 4.86 s.

## Decode in FP4: a custom CUDA kernel for GB10

Reasoning text is generated one token at a time. The seven linear projections in the 64 language layers account for 62.4 GB of BF16 weights:

| Projection | Shape per layer | BF16 total |
|---|---:|---:|
| MLP gate, up, down | gate/up: 25,600 × 5,120; down: 5,120 × 25,600 | 50.3 GB (46.875 GiB) |
| Attention Q, K, V, O | Q: 8,192 × 5,120; K/V: 1,024 × 5,120; O: 5,120 × 8,192 | 12.1 GB (11.25 GiB) |
| Total | | 62.4 GB (58.125 GiB) |

Dividing 62.4 GB by the median BF16 step time of 283 ms gives about 220 GB/s. This is a weight-size estimate of effective bandwidth; it does not measure memory-bus traffic. That is close to the roughly 240 GB/s ceiling measured on GB10 in the Edge work. **On GB10 the GPU reads weights from unified memory, so decode is limited by how fast memory can be read, not by compute.**

Reading less is therefore faster:

| Language-model weights | Time per step |
|---|---:|
| BF16 | 283 ms |
| FP8 | 155 ms |
| FP4 | 100.5 ms |

FP4 uses the matrix-vector (GEMV) kernel written for the Edge model. It reads weights packed at 4 bits and keeps activations and outputs in BF16. It covers the attention and MLP projections of the language model; the vision encoder, the language output head and the trajectory expert stay in BF16. The kernel is built for GB10 with `-gencode=arch=compute_121a,code=sm_121a`. Building for plain `sm_121` falls back to a software path for unpacking 4-bit values and is not faster; see the [Edge repository](https://github.com/nabe2030/alpamayo2-edge-dgx-spark) for the kernel source and that comparison.

"FP4" here is the storage format of the **weights**. It is not a claim about FP4 Tensor Core throughput.

## Fitting the weights into 128 GB of unified memory

On GB10 the CPU and GPU share 128 GB. Holding BF16, FP8 and FP4 copies at the same time for comparison pushes PyTorch's allocation to 109 GiB, which leaves little room. The final layout is:

- Build FP8 weights for prefill and FP4 weights for decode.
- Release the BF16 MLP weights (46.88 GiB), which neither path uses any more.

PyTorch's allocation goes from **66.72 GiB to 59.64 GiB**, with a peak of 62.58 GiB during inference. The original weights on disk are untouched. Because the MLP weights exist twice (FP8 and FP4), the footprint is not much smaller than official BF16.

## Eight configurations

![Time and trajectory shift for eight configurations](../figures/fig2_eight_configs.png)

Before the main run, eight configurations were compared on the same 64 conditions. Left: time per inference. Right: trajectory shift from BF16, the XY distance at matching forecast times averaged over 64 points. Every configuration receives the same random inputs as its BF16 reference (the generation seed for the reasoning text and the diffusion noise).

| Configuration (64 matched conditions) | Time (s) | Shift, median / p90 (cm) | Reasoning text changed |
|---|---:|---:|---:|
| BF16 (baseline; 11.55–11.69 across runs) | about 11.6 | — | — |
| FP8 prefill | 10.74 | 2.1 / 11.0 | 10 |
| FP8 decode | 10.19 | 0.5 / 2.7 | 3 |
| FP8 decode (shared weights) | 10.14 | 0.45 / 5.28 | 6 |
| FP4 decode (round-to-nearest) | 9.50 | 1.2 / 5.9 | 8 |
| FP4 decode (calibrated) | 9.38 | 0.9 / 11.7 | 11 |
| FP8 prefill + FP8 decode | 9.13 | 2.0 / 12.3 | 13 |
| FP8 prefill + FP4 (round-to-nearest) | 8.58 | 2.3 / 12.0 | 10 |
| FP8 prefill + FP4 (calibrated) | 8.53 | 1.3 / 18.9 | 15 |

Three things stand out:

- **FP8 decode moves the trajectory least.** If closeness to BF16 matters more than speed, it is the candidate.
- **FP8 prefill moves the trajectory more than its time saving suggests.** The trajectory expert reads the KV cache produced during prefill directly.
- **Calibrating FP4 showed no clear benefit on these 64 conditions.** Activations were collected from Super on eight AV2 logs not used for evaluation and used to correct the quantization error. The median improved slightly and the 90th percentile got worse. Speed is unchanged.

The main run in [quality.md](quality.md) uses the fastest one, FP8 prefill + calibrated FP4 decode.
