# gen_022 pure win-loss vs Numerith ONNX

Date: 2026-12-07.  A=1, nopass, 10 openings × 2 colours, both engines CUDA.
Mainline is `gen_022` with **pure win-loss** utility and `cpuct=0.25`.
Two conditions, 20 games each: 64 visits and 1000 ms.

## Settings

- Main engine: `build-cuda/shuyi_engine.exe`
  - sha256 `c04be7e80a6f10607a6118d6f5f823d9742944a816aaebf4a42b89eb8414bd8e`
- Main model: `runs/training/tf2-b4c128nbt-nopass-20261204/gen_022/models/tf2-b4c128nbt-s850859-d14305071.bin`
  - sha256 `d621c4d8eb8565a75bcb8b7b025a6a1fa9a8d8598fe1a9b5b190e9b1a531666c`
  - `a_input=1`
- ONNX engine: `numerith_onnx/build/numerith_onnx_engine.exe`
  - sha256 `3e8f11c929e88be368c7c6331ce5fe8f9df593985b79a454b4d6c07059bdce58`
- ONNX model: `numerith_onnx/model/numerith_fp32.onnx`
  - sha256 `efbc60fa63dd7079c083c70d3cde2555a0113534ee7bc384a474d24eefe7ac4a`

Mainline search:

```ini
search.utility = winloss
search.cpuct   = 0.25
```

`capabilities` reported `utility=winloss`, `cpuct=0.25`, `a_input=1`,
`backend=cuda`.  The ONNX side is score-only PUCT, `cpuct=0.25`, unchanged.

## Result

The harness labels results from ONNX's side; the mainline side is the complement.

| condition | mainline W-D-L | mainline score | mainline avg margin | ONNX W-D-L | ONNX score |
|---|---:|---:|---:|---:|---:|
| 64 visits | 3-7-10 | 0.325 | -0.80 | 10-7-3 | 0.675 |
| 1000 ms, default (root 64) | 4-0-16 | 0.200 | -1.40 | 16-0-4 | 0.800 |
| 1000 ms, `root_width=8` | 4-3-13 | 0.275 | -1.15 | 13-3-4 | 0.725 |

At 64 visits the mainline gets 3 wins, 7 draws, 10 losses.  The default 1000 ms
run gets 4 wins, 0 draws, 16 losses.  That default row is not a clean
"more visits" comparison: the clock path also changes the root width.  With the
root pinned to the same 8 moves as the visit path, 1000 ms gets 4 wins, 3 draws,
13 losses, closer to the 64-visit result.

Times: 64 visits 972/213 ms (ONNX/main), default 1000 ms 949/973 ms, root8
1000 ms 924/941 ms.

## Why the default 1000 ms row looked worse

The visit count is not the problem; the clock branch's root width is.

Benchmarks on this machine, same binaries:

| engine | bench 64 | bench 256 | bench 512 |
|---|---:|---:|---:|
| mainline gen_022 | 359.6 vps | 396.3 vps | **402.5 vps** |
| ONNX | 53.4 vps | 78.3 vps | **78.5 vps** |

So 1 s is roughly **400 mainline visits** vs **78 ONNX visits** — a 5.1×
mainline speed advantage.  Direct `genmove` measurements agree:

- mainline 64 visits: **64 visits**, 213 ms;
- mainline 1000 ms: **391 visits**, 1000 ms;
- ONNX 64 visits: **64 visits**, 972 ms;
- ONNX 1000 ms: **77 visits**, 1010 ms.

The default clock path does search more, but it opens `search.root_children`
(64) root moves, while the visit path opens 8 and widens by spent visits.  The
1000 ms run was therefore comparing different search shapes, not just 64 vs 400
visits.  Pinning `search.root_width=8` gives 1000 ms a 400-visit search with the
same 8-move root, and the result moves from 4-0-16 (0.200) to 4-3-13 (0.275).
The remaining difference from the 64-visit 3-7-10 (0.325) is one game.

This is a real mainline issue: the clock branch still uses the wide configured
root.  The match below keeps the default time row for the record, but the
`root_width=8` row is the valid "same root shape, more visits" comparison.

## Reference: gen_020 pure win-loss, 1000 ms

This is the same utility and cpuct, only the model changed:

| condition | mainline W-D-L | mainline score | mainline avg margin | ONNX score |
|---|---:|---:|---:|---:|
| gen_020, 1000 ms | 4-5-11 | 0.325 | -1.05 | 0.675 |
| gen_022, 1000 ms | 4-0-16 | 0.200 | -1.40 | 0.800 |

The win count is unchanged at 4, but five draws became losses.  On this sample,
gen_022 pure win-loss is worse against ONNX than gen_020 pure win-loss at the
same clock.  There is no gen_020 pure-win-loss 64-visit control in the previous
runs, so the 64-visit row is not a model-only comparison.

## By opening

### 64 visits

| opening | ONNX W-L-D | margins |
|---|---:|---|
| (empty) | 1-0-1 | +3, -0 |
| e5:5 | 1-1-0 | -1, +3 |
| e5:5 a5:1 | 0-0-2 | +0, -0 |
| a1:1 i9:1 | 1-1-0 | +2, -3 |
| c3:2 g7:2 | 1-0-1 | +0, +1 |
| e5:5 e6:6 | 2-0-0 | +2, +3 |
| a5:1 e5:5 | 1-0-1 | +0, +3 |
| c7:3 g3:3 | 1-0-1 | +0, +1 |
| b2:1 h8:1 | 0-1-1 | +0, -1 |
| d4:2 f6:2 | 2-0-0 | +1, +2 |

### 1000 ms, default root 64

| opening | ONNX W-L-D | margins |
|---|---:|---|
| (empty) | 2-0-0 | +3, +5 |
| e5:5 | 1-1-0 | +2, -2 |
| e5:5 a5:1 | 1-1-0 | +3, -1 |
| a1:1 i9:1 | 2-0-0 | +5, +1 |
| c3:2 g7:2 | 1-1-0 | +1, -3 |
| e5:5 e6:6 | 2-0-0 | +1, +1 |
| a5:1 e5:5 | 2-0-0 | +1, +1 |
| c7:3 g3:3 | 1-1-0 | +1, -1 |
| b2:1 h8:1 | 2-0-0 | +2, +3 |
| d4:2 f6:2 | 2-0-0 | +3, +2 |

### 1000 ms, root_width=8

| opening | ONNX W-L-D | margins |
|---|---:|---|
| (empty) | 2-0-0 | +4, +1 |
| e5:5 | 1-0-1 | +0, +3 |
| e5:5 a5:1 | 0-2-0 | -2, -1 |
| a1:1 i9:1 | 2-0-0 | +3, +1 |
| c3:2 g7:2 | 2-0-0 | +2, +3 |
| e5:5 e6:6 | 2-0-0 | +3, +2 |
| a5:1 e5:5 | 1-0-1 | +0, +1 |
| c7:3 g3:3 | 0-2-0 | -1, -4 |
| b2:1 h8:1 | 2-0-0 | +3, +2 |
| d4:2 f6:2 | 1-0-1 | +3, -0 |

## All games

### 64 visits

| # | opening | ONNX | winner | margin | ONNX ms | main ms |
|---:|---|---|---|---:|---:|---:|
| 1 | (empty) | red | red | +3 | 995 | 232 |
| 2 | (empty) | black | draw | -0 | 918 | 219 |
| 3 | e5:5 | red | black | -1 | 957 | 192 |
| 4 | e5:5 | black | black | +3 | 917 | 221 |
| 5 | e5:5 a5:1 | red | draw | +0 | 995 | 198 |
| 6 | e5:5 a5:1 | black | draw | -0 | 1220 | 278 |
| 7 | a1:1 i9:1 | red | red | +2 | 1129 | 216 |
| 8 | a1:1 i9:1 | black | red | -3 | 901 | 202 |
| 9 | c3:2 g7:2 | red | draw | +0 | 998 | 238 |
| 10 | c3:2 g7:2 | black | black | +1 | 1030 | 236 |
| 11 | e5:5 e6:6 | red | red | +2 | 1000 | 217 |
| 12 | e5:5 e6:6 | black | black | +3 | 912 | 216 |
| 13 | a5:1 e5:5 | red | draw | +0 | 958 | 191 |
| 14 | a5:1 e5:5 | black | black | +3 | 909 | 183 |
| 15 | c7:3 g3:3 | red | draw | +0 | 972 | 191 |
| 16 | c7:3 g3:3 | black | black | +1 | 906 | 214 |
| 17 | b2:1 h8:1 | red | draw | +0 | 953 | 189 |
| 18 | b2:1 h8:1 | black | red | -1 | 906 | 222 |
| 19 | d4:2 f6:2 | red | red | +1 | 963 | 192 |
| 20 | d4:2 f6:2 | black | black | +2 | 908 | 211 |

### 1000 ms, default root 64

| # | opening | ONNX | winner | margin | ONNX ms | main ms |
|---:|---|---|---|---:|---:|---:|
| 1 | (empty) | red | red | +3 | 950 | 920 |
| 2 | (empty) | black | black | +5 | 960 | 984 |
| 3 | e5:5 | red | red | +2 | 958 | 927 |
| 4 | e5:5 | black | red | -2 | 964 | 987 |
| 5 | e5:5 a5:1 | red | red | +3 | 962 | 994 |
| 6 | e5:5 a5:1 | black | red | -1 | 961 | 984 |
| 7 | a1:1 i9:1 | red | red | +5 | 963 | 998 |
| 8 | a1:1 i9:1 | black | black | +1 | 909 | 985 |
| 9 | c3:2 g7:2 | red | red | +1 | 964 | 995 |
| 10 | c3:2 g7:2 | black | red | -3 | 921 | 985 |
| 11 | e5:5 e6:6 | red | red | +1 | 963 | 926 |
| 12 | e5:5 e6:6 | black | black | +1 | 963 | 987 |
| 13 | a5:1 e5:5 | red | red | +1 | 961 | 927 |
| 14 | a5:1 e5:5 | black | black | +1 | 906 | 984 |
| 15 | c7:3 g3:3 | red | red | +1 | 965 | 995 |
| 16 | c7:3 g3:3 | black | red | -1 | 960 | 986 |
| 17 | b2:1 h8:1 | red | red | +2 | 961 | 927 |
| 18 | b2:1 h8:1 | black | black | +3 | 918 | 983 |
| 19 | d4:2 f6:2 | red | red | +3 | 961 | 996 |
| 20 | d4:2 f6:2 | black | black | +2 | 917 | 986 |

## Notes

- The first 64-visit attempt was interrupted while another session was testing
  the UI; its partial games are not used.  `visits_retry` is the clean 20-game
  run.
- 20 games on 10 fixed openings is not an Elo measurement.  The default clock
  result is distorted by `root_children=64`; use the `root_width=8` row for a
  same-shape 64-vs-1000 ms comparison.
