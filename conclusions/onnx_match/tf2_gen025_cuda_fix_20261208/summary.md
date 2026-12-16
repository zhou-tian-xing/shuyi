# gen_025 vs Numerith ONNX — CUDA forward fix, 64 visits and 1000 ms

Date: 2026-12-08 (Asia/Shanghai). A=1, `nopass`, 20 games on the same
10 fixed openings (each opening once per colour). Both engines CUDA.

## What changed

The CUDA attention block was adding biases in **channel-major** order after
GEMMs that write **token-major** output.  It also dropped the Q/K/V biases
entirely.  The fix adds a token-major bias/activation kernel and applies it to
Q, K, V, attention output and both FFN projections.  This is the difference
between the CUDA net and the CPU/PyTorch net on any model with an attention
block; conv-only trunks were unaffected.

Parity check on gen_025, same position, `analyze red 64`:

| backend | best | winrate | score | visits |
|---|---|---:|---:|---:|
| CUDA | h2:9 | 0.4921 | -0.416 | 64 |
| CPU | h2:9 | 0.4921 | -0.416 | 64 |

On both the empty board and after `e5:5 a5:1`, the full candidate list is
identical (same moves, win rates and visit counts).

## Settings

- Main model: `runs/training/tf2-b4c128nbt-nopass-20261204/gen_025/models/tf2-b4c128nbt-s926475-d15577601.bin`
  - sha256 `ba8902d4e20658938a03a605e1c39d10de8b46d98f455964c110804f3c76b677`
- Main search: **pure win-loss**, `search.cpuct = 1.5`
  - config: [`main_winloss_cpuct1.5.cfg`](../../../runs/onnx_match/tf2_gen025_cuda_fix_20261208/main_winloss_cpuct1.5.cfg)
- ONNX reference: score-only PUCT, `cpuct = 0.25` (unchanged reference engine).
- Main engine: `build-cuda/shuyi_engine.exe`
  - sha256 `124927d5a4f4520c7ddf3fa84ec746bc5771e203086a14106d7fb72720e68399`
- ONNX engine: `numerith_onnx/build/numerith_onnx_engine.exe`
  - sha256 `494f88916a48e5de77c4d7644a0e68b34e6cc0b50600c10b383157d2d5e1eb50`
- ONNX model: `numerith_onnx/model/numerith_fp32.onnx`
  - sha256 `efbc60fa63dd7079c083c70d3cde2555a0113534ee7bc384a474d24eefe7ac4a`

The harness labels W-D-L from ONNX's side; mainline is the complement.

## 64 visits (hard total cap)

Both sides got exactly 64 total root visits.  Non-endgame moves:

| side | moves at cap | exact-endgame `visits=0` | max |
|---|---:|---:|---:|
| mainline | 475 at 64 | 48 | 64 |
| ONNX | 473 at 64 | 50 | 64 |

| side | W-D-L | score | avg margin |
|---|---:|---:|---:|
| **mainline** | **3-5-12** | **0.275** | **-1.55** |
| ONNX | 12-5-3 | 0.725 | +1.55 |

Mainline avg 197 ms/move, ONNX 736 ms/move.

## 1000 ms (same wall clock)

Both sides had 1000 ms per move.  The clock, not a visit cap, is the condition;
tree reuse therefore makes reported root visits vary.

| side | avg visits/move | avg ms/move | W-D-L | score | avg margin |
|---|---:|---:|---:|---:|---:|
| **mainline** | **379** | **942** | **5-5-10** | **0.375** | **-0.40** |
| ONNX | 73 | 922 | 10-5-5 | 0.625 | +0.40 |

Mainline searched about **5.2×** as many root visits per move as ONNX in the
same second, because its per-visit cost is much lower.

## Reading the result

- At equal 64 visits, the fixed CUDA mainline is still behind: 3-5-12 (0.275)
  against ONNX 12-5-3 (0.725).
- At equal 1000 ms, mainline improves to 5-5-10 (0.375) while searching about
  five times as many visits.  It wins two more games and loses two fewer than
  the 64-visit condition, but ONNX still leads 10-5-5.
- This is consistent with the earlier gen_022 hard-cap run (mainline 4-4-12,
  0.300 at 64 vs 64).  Neither the CUDA bias fix nor the change to `cpuct=1.5`
  closes the gap in this 20-game sample; the change from 0.300 to 0.275 is half
  a game (one win became a draw) and is not evidence that 1.5 is better or worse.

20 games on 10 fixed openings is a sanity check, not an Elo measurement.

## Files

- [`v64/match_visits.json`](../../../runs/onnx_match/tf2_gen025_cuda_fix_20261208/v64/match_visits.json)
- [`time1000/match_time.json`](../../../runs/onnx_match/tf2_gen025_cuda_fix_20261208/time1000/match_time.json)
