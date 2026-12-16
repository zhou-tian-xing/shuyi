# b12c336nbt2 gen_010 vs Numerith ONNX — 64 visits and 1000 ms

Date: 2026-12-11 (Asia/Shanghai). A=1, `nopass`, 20 games on the same
10 fixed openings (each opening once per colour). Both engines CUDA.

## Model

`runs/training/tf2-b12c336nbt2-nopass-20261208/gen_010/models/tf2-b12c336nbt2-s1084107-d19186842.bin`

sha256 `1098dc0aaee301b09dfb3bb494c1c2d6c42694ab2c25314fd1b4d37ed8718dd5`

Same architecture as gen_003: v6, 336 channels, mid 168, 12 blocks
(**9 nested-nbt + 3 attention**), 8 heads, `a_input=1`.

## Settings

- Main search: **pure win-loss**, `search.cpuct = 1.5`
  - [`main_winloss_cpuct1.5.cfg`](../../../runs/onnx_match/tf2_b12c336nbt2_gen010_20261211/main_winloss_cpuct1.5.cfg)
- ONNX reference: score-only PUCT, `cpuct = 0.25` (unchanged).
- Main engine: `build-cuda/shuyi_engine.exe`
  - sha256 `aa9b7f6fb269bfe6c61770a0004ffffcdf865286cfba1f81fdfb43569386d0d5`
- ONNX engine: `numerith_onnx/build/numerith_onnx_engine.exe`
  - sha256 `494f88916a48e5de77c4d7644a0e68b34e6cc0b50600c10b383157d2d5e1eb50`
- ONNX model: `numerith_onnx/model/numerith_fp32.onnx`
  - sha256 `efbc60fa63dd7079c083c70d3cde2555a0113534ee7bc384a474d24eefe7ac4a`

The harness labels W-D-L from ONNX's side; mainline is the complement.

## CUDA parity

Empty board, `analyze red 64`: CUDA and CPU return the same best move and the
same full 8-candidate list.

| backend | best | winrate | score |
|---|---|---:|---:|
| CUDA | b2:9 | 0.5958 | -0.086 |
| CPU | b2:9 | 0.5958 | -0.086 |

## 64 visits (hard total cap)

| side | moves at 64 | exact-endgame `visits=0` | max |
|---|---:|---:|---:|
| mainline | 472 | 51 | 64 |
| ONNX | 475 | 48 | 64 |

| side | W-D-L | score | avg margin | avg ms/move |
|---|---:|---:|---:|---:|
| **mainline** | **14-4-2** | **0.800** | **+1.15** | **437** |
| ONNX | 2-4-14 | 0.200 | -1.15 | 739 |

## 1000 ms (same wall clock)

| side | avg visits/move | avg ms/move | W-D-L | score | avg margin |
|---|---:|---:|---:|---:|---:|
| **mainline** | **132** | **946** | **11-6-3** | **0.700** | **+1.05** |
| ONNX | 73 | 918 | 3-6-11 | 0.300 | -1.05 |

At equal time mainline gets **1.8×** ONNX's root visits (132 vs 73).  The
per-visit cost is essentially unchanged from gen_003 (437 ms versus 454 ms for
a 64-visit move).

## Reading the result

- gen_010 wins both conditions: **14-4-2 (0.800)** at 64 visits and
  **11-6-3 (0.700)** at 1000 ms.
- This is a large jump over gen_003 under identical settings: 0.375 → 0.800 at
  64 visits, and 0.375 → 0.700 at 1000 ms.
- The time condition is slightly worse than the 64-visit condition (-0.10,
  three fewer wins), even though mainline searches 1.8× as many visits.  The
  two conditions are different games and the sample is 20 games, so this is
  within noise; it is not evidence that more visits hurt.
- ONNX's W-D-L is now 2-4-14 at 64 visits and 3-6-11 at 1000 ms.

20 games on 10 fixed openings is a sanity check, not an Elo measurement.

## Files

- [`v64/match_visits.json`](../../../runs/onnx_match/tf2_b12c336nbt2_gen010_20261211/v64/match_visits.json)
- [`time1000/match_time.json`](../../../runs/onnx_match/tf2_b12c336nbt2_gen010_20261211/time1000/match_time.json)
