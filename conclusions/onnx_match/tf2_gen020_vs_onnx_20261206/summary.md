# gen_020 vs Numerith ONNX — 2026-12-06

Date: 2026-12-06. A=1, nopass, 10 openings × 2 colours, both engines CUDA.
Mainline is the new `gen_020` v6 weight with `cpuct=0.25` and 1:1
win-rate/margin utility.  The ONNX side is the root-width-fixed build from the
previous evaluation.

## Settings

- Main engine: `build-cuda/shuyi_engine.exe`
  - sha256 `c04be7e80a6f10607a6118d6f5f823d9742944a816aaebf4a42b89eb8414bd8e`
- Main model: `runs/training/tf2-b4c128nbt-nopass-20261204/gen_020/models/tf2-b4c128nbt-s800459-d13456780.bin`
  - sha256 `fa89aa6e3f5cf54cf5e30d21aa14cb87fef0d2a1d3baaae298eae3fecb5300d3`
  - `a_input=1`; A is passed to the network and also used for the terminal score.
- ONNX engine: `numerith_onnx/build/numerith_onnx_engine.exe`
  - sha256 `3e8f11c929e88be368c7c6331ce5fe8f9df593985b79a454b4d6c07059bdce58`
- ONNX model: `numerith_onnx/model/numerith_fp32.onnx`
  - sha256 `efbc60fa63dd7079c083c70d3cde2555a0113534ee7bc384a474d24eefe7ac4a`
  - `a_input=0`; A=1 is applied outside the network.

Mainline search:

```ini
search.utility      = mixed
utility.winloss     = 1.0
utility.score       = 1.0
utility.score_scale = 3.0
search.cpuct        = 0.25
```

`search.cpuct=0.25` is explicit in
`runs/onnx_match/tf2_gen020_vs_onnx_20261206/mixed11_cpuct025.cfg`; it does not
inherit a different default from `build-cuda/shuyi.cfg`.  `capabilities` reported
`utility=mixed`, `cpuct=0.25`, `a_input=1`, `backend=cuda`.

ONNX: score-only PUCT, `cpuct=0.25`, backend CUDA.

## Result

| condition | games | ONNX W-D-L | score | avg ONNX margin | ONNX ms/move | main ms/move |
|---|---:|---:|---:|---:|---:|---:|
| 64 visits | 20 | **12-5-3** | **0.725** | +1.70 | 799 | 198 |
| 1000 ms | 20 | **11-5-4** | **0.675** | +1.15 | 926 | 951 |

ONNX still leads both conditions.  At 64 visits the lead is 0.725; at equal
1000 ms it is 0.675, with a mean margin of +1.15 for ONNX.

## Reference: previous gen_016 numbers

These are **not** a controlled model-only comparison: the previous run used
`gen_016` with `cpuct=1.7`, while this run uses `gen_020` with `cpuct=0.25`.

| condition | gen_016 + cpuct 1.7 | gen_020 + cpuct 0.25 |
|---|---:|---:|
| 64 visits | 12-6-2, 0.750, +1.90 | 12-5-3, 0.725, +1.70 |
| 1000 ms | 11-3-6, 0.625, +1.10 | 11-5-4, 0.675, +1.15 |

At 64 visits the two are effectively level in this sample: same 12 wins, one
draw became a loss, and the mean margin moved by 0.20.  At 1000 ms `gen_020`
converted two losses into draws; the score moved by 0.05.  With 20 games and a
changed `cpuct`, this is a direction check, not a measured model gain.

## By opening

### 64 visits

| opening | ONNX W-L-D | margins |
|---|---:|---|
| (empty) | 2-0-0 | +3, +2 |
| e5:5 | 1-0-1 | +0, +7 |
| e5:5 a5:1 | 1-0-1 | +0, +3 |
| a1:1 i9:1 | 0-1-1 | -1, -0 |
| c3:2 g7:2 | 2-0-0 | +2, +5 |
| e5:5 e6:6 | 1-1-0 | +1, -1 |
| a5:1 e5:5 | 1-0-1 | +3, -0 |
| c7:3 g3:3 | 1-1-0 | -2, +3 |
| b2:1 h8:1 | 1-0-1 | +4, -0 |
| d4:2 f6:2 | 2-0-0 | +3, +2 |

### 1000 ms

| opening | ONNX W-L-D | margins |
|---|---:|---|
| (empty) | 2-0-0 | +3, +2 |
| e5:5 | 1-1-0 | -1, +7 |
| e5:5 a5:1 | 0-0-2 | +0, -0 |
| a1:1 i9:1 | 1-1-0 | -4, +1 |
| c3:2 g7:2 | 1-0-1 | +0, +2 |
| e5:5 e6:6 | 2-0-0 | +1, +3 |
| a5:1 e5:5 | 0-2-0 | -1, -1 |
| c7:3 g3:3 | 2-0-0 | +2, +1 |
| b2:1 h8:1 | 1-0-1 | +5, -0 |
| d4:2 f6:2 | 1-0-1 | +3, -0 |

## All games

### 64 visits

| # | opening | ONNX | winner | margin | ONNX ms | main ms |
|---:|---|---|---|---:|---:|---:|
| 1 | (empty) | red | red | +3 | 830 | 187 |
| 2 | (empty) | black | black | +2 | 807 | 208 |
| 3 | e5:5 | red | draw | +0 | 806 | 182 |
| 4 | e5:5 | black | black | +7 | 830 | 216 |
| 5 | e5:5 a5:1 | red | draw | +0 | 815 | 186 |
| 6 | e5:5 a5:1 | black | black | +3 | 771 | 206 |
| 7 | a1:1 i9:1 | red | black | -1 | 818 | 181 |
| 8 | a1:1 i9:1 | black | draw | -0 | 767 | 208 |
| 9 | c3:2 g7:2 | red | red | +2 | 778 | 179 |
| 10 | c3:2 g7:2 | black | black | +5 | 820 | 219 |
| 11 | e5:5 e6:6 | red | red | +1 | 819 | 191 |
| 12 | e5:5 e6:6 | black | red | -1 | 759 | 190 |
| 13 | a5:1 e5:5 | red | red | +3 | 812 | 185 |
| 14 | a5:1 e5:5 | black | draw | -0 | 766 | 214 |
| 15 | c7:3 g3:3 | red | black | -2 | 830 | 208 |
| 16 | c7:3 g3:3 | black | black | +3 | 778 | 210 |
| 17 | b2:1 h8:1 | red | red | +4 | 817 | 181 |
| 18 | b2:1 h8:1 | black | draw | -0 | 776 | 215 |
| 19 | d4:2 f6:2 | red | red | +3 | 820 | 195 |
| 20 | d4:2 f6:2 | black | black | +2 | 768 | 207 |

### 1000 ms

| # | opening | ONNX | winner | margin | ONNX ms | main ms |
|---:|---|---|---|---:|---:|---:|
| 1 | (empty) | red | red | +3 | 952 | 927 |
| 2 | (empty) | black | black | +2 | 898 | 976 |
| 3 | e5:5 | red | black | -1 | 910 | 920 |
| 4 | e5:5 | black | black | +7 | 905 | 980 |
| 5 | e5:5 a5:1 | red | draw | +0 | 948 | 917 |
| 6 | e5:5 a5:1 | black | draw | -0 | 897 | 971 |
| 7 | a1:1 i9:1 | red | black | -4 | 950 | 923 |
| 8 | a1:1 i9:1 | black | black | +1 | 899 | 979 |
| 9 | c3:2 g7:2 | red | draw | +0 | 944 | 920 |
| 10 | c3:2 g7:2 | black | black | +2 | 908 | 980 |
| 11 | e5:5 e6:6 | red | red | +1 | 949 | 930 |
| 12 | e5:5 e6:6 | black | black | +3 | 905 | 982 |
| 13 | a5:1 e5:5 | red | black | -1 | 952 | 922 |
| 14 | a5:1 e5:5 | black | red | -1 | 907 | 981 |
| 15 | c7:3 g3:3 | red | red | +2 | 954 | 931 |
| 16 | c7:3 g3:3 | black | black | +1 | 951 | 981 |
| 17 | b2:1 h8:1 | red | red | +5 | 954 | 919 |
| 18 | b2:1 h8:1 | black | draw | -0 | 913 | 982 |
| 19 | d4:2 f6:2 | red | red | +3 | 911 | 917 |
| 20 | d4:2 f6:2 | black | draw | -0 | 913 | 974 |

## Notes

- The first start of the 64-visit run was cancelled to make `cpuct=0.25`
  explicit; it produced only game 1 and is not used.  Both tables above come from
  the fresh runs with `mixed11_cpuct025.cfg`.
- The ONNX engine is the same binary as the previous root-width-fixed
  evaluation; no ONNX code changed for this match.
- 20 games on 10 fixed openings is not an Elo measurement.  The sample cannot
  separate a 0.025–0.05 score change from noise.
