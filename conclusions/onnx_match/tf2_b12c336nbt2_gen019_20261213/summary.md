# b12c336nbt2 gen_019 vs Numerith ONNX — 64 visits and 1000 ms

Date: 2026-12-13 (Asia/Shanghai). A=1, `nopass`, 20 games on the same
10 fixed openings (each opening once per colour). Both engines CUDA.

## Model

`runs/training/tf2-b12c336nbt2-nopass-20261208/gen_019/models/tf2-b12c336nbt2-s1181419-d22463501.bin`

sha256 `bb19b7cdc48d16a4a94c1a78d9634b418915b41e38669d2521bc958cdb06cd7a`

Same architecture as gen_003/gen_010: v6, 336 channels, mid 168, 12 blocks
(**9 nested-nbt + 3 attention**), 8 heads, `a_input=1`.

## Settings

- Main search: **pure win-loss**, `search.cpuct = 1.5`
  - [`main_winloss_cpuct1.5.cfg`](../../../runs/onnx_match/tf2_b12c336nbt2_gen019_20261213/main_winloss_cpuct1.5.cfg)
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
| CUDA | h8:9 | 0.5891 | 0.037 |
| CPU | h8:9 | 0.5891 | 0.037 |

## 64 visits (hard total cap)

| side | moves at 64 | exact-endgame `visits=0` | max |
|---|---:|---:|---:|
| mainline | 473 | 50 | 64 |
| ONNX | 474 | 49 | 64 |

| side | W-D-L | score | avg margin | avg ms/move |
|---|---:|---:|---:|---:|
| **mainline** | **15-0-5** | **0.750** | **+0.85** | **445** |
| ONNX | 5-0-15 | 0.250 | -0.85 | 762 |

## 1000 ms (same wall clock)

| side | avg visits/move (nonzero) | avg ms/move | W-D-L | score | avg margin |
|---|---:|---:|---:|---:|---:|
| **mainline** | **112** | **951** | **16-4-0** | **0.900** | **+2.20** |
| ONNX | 56 | 929 | 0-4-16 | 0.100 | -2.20 |

At equal time mainline gets about **2.0×** ONNX's non-endgame root visits
(112 vs 56).  There are four draws and no ONNX wins.

## Reading the result

- 64v64: mainline **15-0-5 (0.750)**, ONNX **5-0-15 (0.250)**.
- 1000ms: mainline **16-4-0 (0.900)**, ONNX **0-4-16 (0.100)**.
- 64v64 is essentially level with gen_010 (0.750 versus 0.800, half a game).
- 1000ms is clearly better than gen_010 (0.900 versus 0.700); ONNX drops to
  0.100.
- The time condition is now better than 64v64, and mainline is unbeaten in it.

20 games on 10 fixed openings is a sanity check, not an Elo measurement.

## Files

- [`v64/match_visits.json`](../../../runs/onnx_match/tf2_b12c336nbt2_gen019_20261213/v64/match_visits.json)
- [`time1000/match_time.json`](../../../runs/onnx_match/tf2_b12c336nbt2_gen019_20261213/time1000/match_time.json)
