# Speed and effect on the output

## Main run: 264 conditions

34 scenes from 17 Argoverse 2 validation logs, with generation seeds and diffusion noises assigned to make 264 conditions, were run in three configurations. The eight logs used to calibrate FP4 are excluded. These are not 264 independent drives; the same scenes appear with different random inputs.

| Configuration | Total time (median) | Saving vs. BF16 (median) | Shift from BF16 (median / p90) | Error vs. recorded drive (median) |
|---|---:|---:|---:|---:|
| BF16 | 12.80 s | — | — | 3.42 m |
| FP4 decode | 9.89 s | 2.82 s | 5.8 cm / 32.7 cm | 3.44 m |
| FP8 prefill + FP4 decode | **8.85 s** | **3.92 s** | **8.7 cm / 37.8 cm** | **3.43 m** |

The saving is the median of per-condition differences. BF16 and FP4 decode alternate order per condition. FP8 prefill + FP4 decode runs the same conditions later, because that layout releases the BF16 weights.

The speedup does not come from shorter reasoning. The median number of generated tokens is 15 in all three configurations. Restricted to conditions where the token count matches BF16, the saving is 2.82 s (206 pairs) and 3.87 s (195 pairs), essentially the same as overall.

The right-hand column was measured without a navigation instruction and with approximate virtual camera poses. It cannot be compared with errors from other setups. What it shows is that the three configurations are nearly equal.

## The quantization effect is 3.5% of the seed-to-seed spread

Super samples its reasoning text and generates the trajectory by diffusion, so the same input gives different outputs under different random inputs. That spread is the yardstick for judging the effect of quantization.

| Comparison | Pairs | Shift, median | p90 | Reasoning text identical |
|---|---:|---:|---:|---:|
| BF16 vs. BF16 (same scene, different random inputs) | 896 | 2.49 m | 6.92 m | 19% |
| BF16 vs. FP4 decode (same random inputs) | 264 | 5.8 cm | 32.7 cm | 72% |
| BF16 vs. FP8 prefill + FP4 decode (same random inputs) | 264 | 8.7 cm | 37.8 cm | 67% |

The change from quantization is 2–3.5% of the spread from changing the random inputs. The 896 BF16 pairs share forecasts and are not independent trials; both the generation seed and the diffusion noise differ within a pair.

The change is not uniform. In each quantized configuration, 10 of 264 conditions shift by more than 1 m. With FP8 prefill + FP4 decode the reasoning text changes in 88 conditions: punctuation only in 5, a paraphrase in 24, a difference in content (signal color, object, action, …) in 58, and 1 left unclassified. "Difference in content" includes, for example, "stop for a red light" becoming "stop for a yellow light". It is not a count of reversed driving decisions.

The next figure is the single condition with the largest shift from BF16 (7.46 m on average). It is chosen as the extreme, not as a typical case.

![The condition with the largest trajectory shift](../figures/outlier.png)

BF16 moves about 8 m and stops; the two quantized configurations move about 26 m and turn left. The recorded drive moved about 18 m and had started to turn left. This is not a small numerical drift but a split between two behaviors, stopping and going. The reasoning texts split too: BF16 brakes for a yellow light, and FP8 prefill + FP4 decode brakes to yield to a crossing truck. Up to about 4.5 s the quantized configurations are closer to the recorded drive, so neither side is simply "right". As the table above shows, BF16 itself changes its reasoning and trajectory this much when only the random inputs change.

*Recorded AV2 poses transformed into the ego frame, overlaid with forecasts and planar error. © 2021 Argo AI, LLC; derived figure under CC BY-NC-SA 4.0.*

## Stopped scenes: reasoning text and trajectory can disagree

![Maximum forward distance for 192 stopped-vehicle conditions](../figures/fig3_stop_scatter.png)

On two logs where the vehicle is stationary, forecasts start at offsets of 0, 1 and 2 s with 32 diffusion noises each: 192 conditions. The horizontal axis is the maximum forward distance over 6.4 s predicted by BF16; the vertical axis is the same for FP8 prefill + FP4 decode.

- The points lie along the diagonal. Quantization hardly changes the trajectory for a given noise.
- **BF16 itself predicts more than 5 m of forward motion in 12 of 192 conditions.** Even when the reasoning text says to stop for a red light, some diffusion noises yield a trajectory that moves. The quantized configuration does so in 11.
- Only one condition crosses the 5 m line (red point): 6.94 m in BF16, 0.59 m quantized. Both reasoning texts are "Stop due to red traffic light", differing only in the final period. With the same noise, FP8 prefill alone gives 0.60 m and FP4 decode alone gives 6.23 m, so this one change comes from the prefill side.

One changed case does not show that quantization improves stopping. What the data shows is that the reasoning text and the trajectory can disagree, and that this happens about as often before and after quantization.
