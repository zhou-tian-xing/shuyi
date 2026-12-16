# gen_022 pure win-loss — hard total visit caps

Date: 2026-12-07.  A=1, nopass, 10 openings × 2 colours, both engines CUDA.
Mainline: `gen_022`, pure win-loss, `cpuct=0.25`.

## What changed

The old `visits` field was a **per-call simulation count**, so tree reuse made a
"64-visit" move report 64, 65, 73 or more.  Both engines now treat the request as
a **hard total cap on the root**:

- if the root already has enough visits, return that tree and move immediately;
- otherwise stop as soon as the root reaches the cap;
- the exact-endgame solver still returns `visits=0`; those moves are not search
  visits.

Verified in the 64-vs-64 match, every non-endgame move is exactly at the cap:

| side | 64-visit moves | 0-visit endgame | >64 |
|---|---:|---:|---:|
| mainline | 472 | 51 | 0 |
| ONNX | 473 | 50 | 0 |

In the 320-vs-64 match:

| side | cap moves | 0-visit endgame | max |
|---|---:|---:|---:|
| mainline | 475 at 320 | 48 | 320 |
| ONNX | 474 at 64 | 49 | 64 |

## Results

The harness labels results from ONNX's side; mainline is the complement.

| condition | mainline W-D-L | mainline score | mainline avg margin | ONNX W-D-L | ONNX score |
|---|---:|---:|---:|---:|---:|
| 64 vs 64 | 4-4-12 | 0.300 | -0.75 | 12-4-4 | 0.700 |
| 320 vs 64 | 4-6-10 | 0.350 | -0.80 | 10-6-4 | 0.650 |

The hard 64-vs-64 match gives mainline 4 wins, 4 draws, 12 losses (0.300).  This
is close to the old nominal 64-visit result (3-7-10, 0.325); the one-game
difference is the same small-sample noise.

With **5× the mainline visits (320 vs ONNX 64)**, mainline improves from 0.300 to
0.350: the four wins stay four wins, two losses become draws.  ONNX still leads
10-6-4 (0.650).  So more visits help the mainline slightly, but in this sample
they do not close the gap to ONNX.

The mainline mean margin goes from -0.75 to -0.80; the extra visits change two
losses into draws without changing the overall margin much.

## Settings

- Main engine: `build-cuda/shuyi_engine.exe`
  - sha256 `4f28561f53c0727a7bcacd4a5befc6db5e010f95b90c45c1f33a08e06a5d5bd3`
- Main model: `tf2-b4c128nbt-s850859-d14305071.bin`
  - sha256 `d621c4d8eb8565a75bcb8b7b025a6a1fa9a8d8598fe1a9b5b190e9b1a531666c`
- ONNX engine: `numerith_onnx/build/numerith_onnx_engine.exe`
  - sha256 `494f88916a48e5de77c4d7644a0e68b34e6cc0b50600c10b383157d2d5e1eb50`
- ONNX model: `numerith_onnx/model/numerith_fp32.onnx`
  - sha256 `efbc60fa63dd7079c083c70d3cde2555a0113534ee7bc384a474d24eefe7ac4a`

```ini
search.utility = winloss
search.cpuct   = 0.25
```

## Notes

- This run uses hard totals only; no time limit is involved.
- 20 games on 10 fixed openings is not an Elo measurement.
