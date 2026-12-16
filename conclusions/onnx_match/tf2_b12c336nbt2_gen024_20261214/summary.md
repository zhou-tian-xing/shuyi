# b12c336nbt2 gen_024 vs Numerith ONNX — 64 and 128 visits

Date: 2026-12-14 (Asia/Shanghai). A=1, `nopass`, 20 games per condition on the
same 10 fixed openings (each opening once per colour). Both engines CUDA.

## Model

`runs/training/tf2-b12c336nbt2-nopass-20261208/gen_024/models/tf2-b12c336nbt2-s1259387-d25087317.bin`

sha256 `53ad7f6f6880a2e0583b4286337c63537aa0d1529aaa655de053837036e60697`

Header: v6, **40 planes**, feature layout v2, 336 channels, mid 168, 12 blocks
(**9 nested-nbt + 3 attention**), 8 heads, ownership head, `a_input=1`.

## Settings

- Main search: **pure win-loss**, `search.cpuct = 1.5`
  - [`main_winloss_cpuct1.5.cfg`](../../../runs/onnx_match/tf2_b12c336nbt2_gen024_20261214/main_winloss_cpuct1.5.cfg)
- ONNX reference: score-only PUCT, `cpuct = 0.25` (unchanged).
- Conditions: **same visits only**, 64 and 128. No time-control condition.
- Main engine: `build-cuda/shuyi_engine.exe`
  - sha256 `aa9b7f6fb269bfe6c61770a0004ffffcdf865286cfba1f81fdfb43569386d0d5`
- ONNX engine: `numerith_onnx/build/numerith_onnx_engine.exe`
  - sha256 `494f88916a48e5de77c4d7644a0e68b34e6cc0b50600c10b383157d2d5e1eb50`
- ONNX model: `numerith_onnx/model/numerith_fp32.onnx`
  - sha256 `efbc60fa63dd7079c083c70d3cde2555a0113534ee7bc384a474d24eefe7ac4a`

The harness labels W-D-L from ONNX's side; mainline is the complement.

## 64 visits (hard total cap)

| side | moves at 64 | exact-endgame `visits=0` | max |
|---|---:|---:|---:|
| mainline | 471 | 52 | 64 |
| ONNX | 473 | 50 | 64 |

| side | W-D-L | score | avg margin | avg ms/move |
|---|---:|---:|---:|---:|
| **mainline** | **17-2-1** | **0.900** | **+1.55** | **451** |
| ONNX | 1-2-17 | 0.100 | -1.55 | 763 |

## 128 visits (hard total cap)

| side | moves at 128 | exact-endgame `visits=0` | max |
|---|---:|---:|---:|
| mainline | 472 | 51 | 128 |
| ONNX | 472 | 51 | 128 |

| side | W-D-L | score | avg margin | avg ms/move |
|---|---:|---:|---:|---:|
| **mainline** | **19-1-0** | **0.975** | **+2.60** | **852** |
| ONNX | 0-1-19 | 0.025 | -2.60 | 1493 |

## Reading the result

- At equal 64 visits mainline wins **17-2-1 (0.900)**; ONNX's only win is one
  game, plus two draws.
- Doubling to 128 visits improves mainline to **19-1-0 (0.975)**: it is
  unbeaten, ONNX draws one game and loses the other nineteen.  ONNX's average
  margin falls from -1.55 to -2.60.
- Per-move cost at equal visits: mainline **451 ms → 852 ms**, ONNX
  **763 ms → 1493 ms**.  Both roughly double, as expected; mainline remains
  about 1.7× faster per move.
- This is stronger than gen_019 at 64 visits (0.750), and gen_024 is the first
  model in this series to reach 0.975 against ONNX at 128 visits.

20 games on 10 fixed openings is a sanity check, not an Elo measurement.

## Files

- [`v64/match_visits.json`](../../../runs/onnx_match/tf2_b12c336nbt2_gen024_20261214/v64/match_visits.json)
- [`v128/match_visits.json`](../../../runs/onnx_match/tf2_b12c336nbt2_gen024_20261214/v128/match_visits.json)
