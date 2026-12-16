# b12c336nbt2 gen_003 vs Numerith ONNX — 64 visits and 1000 ms

Date: 2026-12-10 (Asia/Shanghai). A=1, `nopass`, 20 games on the same
10 fixed openings (each opening once per colour). Both engines CUDA.

## Model

`runs/training/tf2-b12c336nbt2-nopass-20261208/gen_003/models/tf2-b12c336nbt2-s1039851-d17697474.bin`

sha256 `9b7eebfd629bec511b73a6c3d6869add5d9bcc37961cb64a1de2b5616ea30c08`

Header: v6, 37 planes, 336 channels, mid 168, 12 blocks, 8 heads,
**9 nested-nbt (kind 1) + 3 attention (kind 2)**.  This is the first match that
exercises the nested-bottleneck CUDA path.

## Settings

- Main search: **pure win-loss**, `search.cpuct = 1.5`
  - [`main_winloss_cpuct1.5.cfg`](../../../runs/onnx_match/tf2_b12c336nbt2_20261210/main_winloss_cpuct1.5.cfg)
- ONNX reference: score-only PUCT, `cpuct = 0.25` (unchanged).
- Main engine: `build-cuda/shuyi_engine.exe`
  - sha256 `aa9b7f6fb269bfe6c61770a0004ffffcdf865286cfba1f81fdfb43569386d0d5`
- ONNX engine: `numerith_onnx/build/numerith_onnx_engine.exe`
  - sha256 `494f88916a48e5de77c4d7644a0e68b34e6cc0b50600c10b383157d2d5e1eb50`
- ONNX model: `numerith_onnx/model/numerith_fp32.onnx`
  - sha256 `efbc60fa63dd7079c083c70d3cde2555a0113534ee7bc384a474d24eefe7ac4a`

The harness labels W-D-L from ONNX's side; mainline is the complement.

## CUDA parity

Same position, `analyze red 64`, CUDA versus CPU.  The full 8-candidate list is
identical (move, win rate and visits):

| position | best | winrate | score |
|---|---|---:|---:|
| empty | b2:9 | 0.3329 | -1.112 |
| `e5:5 a5:1` | h8:9 | 0.2824 | -1.248 |

This checks both new code paths: the nested residual and the token-major
attention biases.

## 64 visits (hard total cap)

| side | moves at 64 | exact-endgame `visits=0` | max |
|---|---:|---:|---:|
| mainline | 472 | 51 | 64 |
| ONNX | 474 | 49 | 64 |

| side | W-D-L | score | avg margin | avg ms/move |
|---|---:|---:|---:|---:|
| **mainline** | **5-5-10** | **0.375** | **-0.40** | **454** |
| ONNX | 10-5-5 | 0.625 | +0.40 | 800 |

## 1000 ms (same wall clock)

| side | avg visits/move | avg ms/move | W-D-L | score | avg margin |
|---|---:|---:|---:|---:|---:|
| **mainline** | **132** | **958** | **5-5-10** | **0.375** | **-0.40** |
| ONNX | 69 | 925 | 10-5-5 | 0.625 | +0.40 |

The larger net costs about 2.3× more wall time per 64-visit search than gen_025
(454 ms versus 197 ms), so at equal time mainline gets only **1.9×** ONNX's root
visits, not the ~5× seen with gen_025.

## Reading the result

- At equal 64 visits mainline is **5-5-10 (0.375)**, two wins better than
  gen_025's 3-5-12 (0.275) under the same settings.
- At 1000 ms both conditions give exactly the same W-D-L and average margin:
  **5-5-10, -0.40**; the extra visits do not change any result in this sample.
- ONNX still leads **10-5-5 (0.625)** in both conditions.
- The model is therefore a clear improvement over gen_025 at short search, but
  it does not close the gap to ONNX, and its higher per-visit cost removes the
  time-condition visit advantage.

20 games on 10 fixed openings is a sanity check, not an Elo measurement.

## Files

- [`v64/match_visits.json`](../../../runs/onnx_match/tf2_b12c336nbt2_20261210/v64/match_visits.json)
- [`time1000/match_time.json`](../../../runs/onnx_match/tf2_b12c336nbt2_20261210/time1000/match_time.json)
