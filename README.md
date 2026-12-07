# Fixed-Point Tiled Attention for FPGA

A Python reference model for a single-head scaled dot-product attention accelerator. The current milestone verifies tiled inference in FP64, fixed-point QK scoring, and the online Softmax row state.

## Architecture Overview

The target configuration uses a sequence length of 32, a head dimension of 16, and a 4×4 query/key score tile. The planned FPGA datapath reuses a MAC unit for QK scoring and PV accumulation. The Python implementation currently includes:

- Dense and tiled end-to-end FP64 references in [sdpa_ref.py](sdpa_ref.py).
- Signed 16-bit Q/K inputs with 12 fractional bits, a 36-bit signed accumulator requirement, and 4×4 score tiles with a separate causal validity mask in [fixed_score.py](fixed_score.py).
- An online update for the row maximum and softmax denominator. This step decodes the fixed-point scores and uses FP64 exponentials. Fixed-point exponentials and PV accumulation are pending.

## Quick Start / Reproducibility

Use Python 3.10 or later. Both scripts use the standard library. Run the following commands from the repository root.

```sh
python sdpa_ref.py
python fixed_score.py
```

## Verification & Accuracy

| Check | Coverage | Result |
|---|---|---:|
| Tiled vs. dense FP64 attention output | 82 comparisons, including causal masking, partial tiles, and rescaling | Max absolute error `6.661338e-16` |
| Fixed-point score tiles and masks | 4 cases, with every score and mask entry checked | Pass |
| Online Softmax row state | First update, rescaling, fully masked tiles, and an unchanged maximum | Pass |
| Fixed-point vs. FP64 scaled QK scores | 320 scores with Q/K sampled uniformly from `[-2, 2]` | Max absolute error `3.262126e-04`, MSE `1.213646e-08` |

The fixed-point error figures cover scaled QK scores only. See the [verification report](docs/reports/model_verification.md) and the [first engineering note](docs/blog/01_why_flashattention_and_tiling.md).

## Hardware Utilization (PPA)

RTL synthesis and implementation are pending. LUT, FF, DSP, BRAM, maximum clock frequency, and cycle counts will be reported once hardware results are available.
