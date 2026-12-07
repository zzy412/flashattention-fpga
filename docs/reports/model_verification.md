# Python Model Verification

Run these commands from the repository root with Python 3.10 or later.

```sh
python sdpa_ref.py
python fixed_score.py
```

## Measured results

| Measurement | Samples | Maximum absolute error | Mean squared error |
|---|---:|---:|---:|
| Tiled FP64 attention output vs. dense FP64 | 82 model comparisons | `6.661338e-16` | |
| Fixed-point scaled QK vs. FP64 scaled QK | 320 individual scores | `3.262126e-04` | `1.213646e-08` |

The FP64 regression includes causal and non-causal attention, partial tiles, and a directed case where a later block raises the row maximum. The QK score benchmark uses seed `2026` and 20 pairs of 4×16 input matrices with entries sampled uniformly from `[-2, 2]`. Each matrix pair produces 16 scores. The reported MSE averages the squared score error over those 320 scores.

## Directed checks

- The signed single-score example decodes to `-2.0`. The self-checks also cover saturation, ties-to-even and arithmetic right shift.
- All 16 entries in each of four score tiles are checked against single-score computation. The expected masks cover a fully valid block, a diagonal block, a fully masked block, and causal mode disabled.
- Online Softmax starts with `(m, l) = (None, 0.0)`. For successive valid score groups `[0, 0]` and `[2, 2]`, it reaches `m = 2` and `l = 2 + 2e⁻²`. Masked scores leave the state unchanged. A later valid score of 1 leaves the maximum at 2 and adds `e⁻¹` to the denominator.

The row-state checks use FP64 exponentials after score decoding. Fixed-point end-to-end attention error and hardware measurements remain pending.
