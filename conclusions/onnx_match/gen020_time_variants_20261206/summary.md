# gen_020 vs Numerith ONNX — 1000 ms utility/cpuct variants

Date: 2026-12-06.  A=1, nopass, 10 openings × 2 colours, both engines CUDA, same
1000 ms budget.  Mainline is `gen_020` (`a_input=1`);
the ONNX engine is the root-width-fixed build, unchanged.

## Settings

| variant | mainline search setting |
|---|---|
| baseline mixed, cpuct 0.25 | `utility=mixed`, winloss 1.0, score 1.0, scale 3.0, `cpuct=0.25` |
| pure win-loss | `utility=winloss`, `cpuct=0.25` |
| pure score | `utility=score`, `score_cpuct=0.25`, `score.scale=10.0` |
| mixed, cpuct 1.5 | `utility=mixed`, winloss 1.0, score 1.0, scale 3.0, `cpuct=1.5` |

The baseline is the prior `tf2_gen020_vs_onnx_20261206/time` run with the same
model, engine and ONNX binary.  The three new variants each use an explicit
config file:

- `runs/onnx_match/gen020_time_variants_20261206/winloss.cfg`
- `runs/onnx_match/gen020_time_variants_20261206/score.cfg`
- `runs/onnx_match/gen020_time_variants_20261206/cpuct15.cfg`

`capabilities` reported the expected mode and constants:

- win-loss: `utility=winloss cpuct=0.25`
- score: `utility=score score_search=1 score_puct=0.25`
- cpuct 1.5: `utility=mixed cpuct=1.5`

Binaries and model:

- Main engine: `build-cuda/shuyi_engine.exe`
  - sha256 `c04be7e80a6f10607a6118d6f5f823d9742944a816aaebf4a42b89eb8414bd8e`
- Main model: `tf2-b4c128nbt-s800459-d13456780.bin`
  - sha256 `fa89aa6e3f5cf54cf5e30d21aa14cb87fef0d2a1d3baaae298eae3fecb5300d3`
- ONNX engine: `numerith_onnx/build/numerith_onnx_engine.exe`
  - sha256 `3e8f11c929e88be368c7c6331ce5fe8f9df593985b79a454b4d6c07059bdce58`
- ONNX model: `numerith_onnx/model/numerith_fp32.onnx`
  - sha256 `efbc60fa63dd7079c083c70d3cde2555a0113534ee7bc384a474d24eefe7ac4a`

## Result

The match harness labels every result from **ONNX's** side.  The mainline side is
the complement: mainline wins = ONNX losses, mainline losses = ONNX wins, draws
are shared.

| mainline setting | mainline W-D-L | mainline score | mainline avg margin | ONNX W-D-L | ONNX score |
|---|---:|---:|---:|---:|---:|
| mixed 1:1, cpuct 0.25 (baseline) | 4-5-11 | 0.325 | -1.15 | 11-5-4 | 0.675 |
| pure win-loss, cpuct 0.25 | 4-5-11 | 0.325 | -1.05 | 11-5-4 | 0.675 |
| pure score, score_cpuct 0.25 | **0-1-19** | **0.025** | **-6.35** | **19-1-0** | **0.975** |
| mixed 1:1, cpuct 1.5 | 4-3-13 | 0.275 | -1.00 | 13-3-4 | 0.725 |

Read from the mainline side, the conclusions are the opposite of the ONNX-side
reading:

- **Pure win-loss** is flat: same 4-5-11 as mixed.  The average margin improves
  slightly, from -1.15 to -1.05, but the score is identical at 0.325.
- **Pure score** collapses: **0 wins, 1 draw, 19 losses**, average margin -6.35.
  ONNX wins 19 of 20.  This is by far the worst variant for the mainline.  The
  score-only objective does not transfer from the ONNX engine to this mainline
  score head/search combination.
- **cpuct 1.5** is worse on the mainline's W-D-L: 4-3-13 instead of 4-5-11.  The
  four wins stay four wins; two draws become losses.  Its average margin is
  slightly better (-1.00 vs -1.15), so the losses are narrower, but the score
  drops from 0.325 to 0.275.  It is not an upgrade.

The best mainline setting in this set remains **mixed 1:1 or pure win-loss with
cpuct 0.25**.  Pure score should not be used for this model/search combination.

## By opening

### Baseline: mixed 1:1, cpuct 0.25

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

### Pure win-loss, cpuct 0.25

| opening | ONNX W-L-D | margins |
|---|---:|---|
| (empty) | 1-0-1 | +4, -0 |
| e5:5 | 1-1-0 | -1, +4 |
| e5:5 a5:1 | 1-0-1 | +2, -0 |
| a1:1 i9:1 | 0-1-1 | +0, -2 |
| c3:2 g7:2 | 2-0-0 | +2, +1 |
| e5:5 e6:6 | 2-0-0 | +2, +2 |
| a5:1 e5:5 | 1-0-1 | +4, -0 |
| c7:3 g3:3 | 1-1-0 | +3, -4 |
| b2:1 h8:1 | 1-1-0 | +2, -1 |
| d4:2 f6:2 | 1-0-1 | +3, -0 |

### Pure score, score_cpuct 0.25

| opening | ONNX W-L-D | margins |
|---|---:|---|
| (empty) | 2-0-0 | +11, +4 |
| e5:5 | 2-0-0 | +12, +5 |
| e5:5 a5:1 | 2-0-0 | +2, +6 |
| a1:1 i9:1 | 2-0-0 | +6, +6 |
| c3:2 g7:2 | 2-0-0 | +6, +5 |
| e5:5 e6:6 | 1-0-1 | +0, +5 |
| a5:1 e5:5 | 2-0-0 | +3, +7 |
| c7:3 g3:3 | 2-0-0 | +12, +8 |
| b2:1 h8:1 | 2-0-0 | +11, +5 |
| d4:2 f6:2 | 2-0-0 | +8, +5 |

### Mixed 1:1, cpuct 1.5

| opening | ONNX W-L-D | margins |
|---|---:|---|
| (empty) | 1-0-1 | +4, -0 |
| e5:5 | 1-0-1 | +1, -0 |
| e5:5 a5:1 | 1-1-0 | +1, -1 |
| a1:1 i9:1 | 1-1-0 | +3, -2 |
| c3:2 g7:2 | 2-0-0 | +1, +2 |
| e5:5 e6:6 | 1-1-0 | -1, +1 |
| a5:1 e5:5 | 2-0-0 | +4, +2 |
| c7:3 g3:3 | 1-0-1 | +1, -0 |
| b2:1 h8:1 | 2-0-0 | +4, +1 |
| d4:2 f6:2 | 1-1-0 | +3, -4 |

## All games

### Pure win-loss, cpuct 0.25

| # | opening | ONNX | winner | margin | ONNX ms | main ms |
|---:|---|---|---|---:|---:|---:|
| 1 | (empty) | red | red | +4 | 954 | 990 |
| 2 | (empty) | black | draw | -0 | 900 | 976 |
| 3 | e5:5 | red | black | -1 | 951 | 927 |
| 4 | e5:5 | black | black | +4 | 901 | 977 |
| 5 | e5:5 a5:1 | red | red | +2 | 950 | 919 |
| 6 | e5:5 a5:1 | black | draw | -0 | 901 | 976 |
| 7 | a1:1 i9:1 | red | draw | +0 | 950 | 924 |
| 8 | a1:1 i9:1 | black | red | -2 | 898 | 973 |
| 9 | c3:2 g7:2 | red | red | +2 | 945 | 917 |
| 10 | c3:2 g7:2 | black | black | +1 | 897 | 970 |
| 11 | e5:5 e6:6 | red | red | +2 | 947 | 917 |
| 12 | e5:5 e6:6 | black | black | +2 | 894 | 974 |
| 13 | a5:1 e5:5 | red | red | +4 | 951 | 919 |
| 14 | a5:1 e5:5 | black | draw | -0 | 920 | 983 |
| 15 | c7:3 g3:3 | red | red | +3 | 958 | 922 |
| 16 | c7:3 g3:3 | black | red | -4 | 912 | 951 |
| 17 | b2:1 h8:1 | red | red | +2 | 963 | 918 |
| 18 | b2:1 h8:1 | black | red | -1 | 913 | 955 |
| 19 | d4:2 f6:2 | red | red | +3 | 963 | 920 |
| 20 | d4:2 f6:2 | black | draw | -0 | 902 | 962 |

### Pure score, score_cpuct 0.25

| # | opening | ONNX | winner | margin | ONNX ms | main ms |
|---:|---|---|---|---:|---:|---:|
| 1 | (empty) | red | red | +11 | 913 | 915 |
| 2 | (empty) | black | black | +4 | 911 | 912 |
| 3 | e5:5 | red | red | +12 | 962 | 922 |
| 4 | e5:5 | black | black | +5 | 919 | 972 |
| 5 | e5:5 a5:1 | red | red | +2 | 970 | 929 |
| 6 | e5:5 a5:1 | black | black | +6 | 914 | 981 |
| 7 | a1:1 i9:1 | red | red | +6 | 962 | 921 |
| 8 | a1:1 i9:1 | black | black | +6 | 911 | 972 |
| 9 | c3:2 g7:2 | red | red | +6 | 965 | 925 |
| 10 | c3:2 g7:2 | black | black | +5 | 923 | 980 |
| 11 | e5:5 e6:6 | red | draw | +0 | 965 | 926 |
| 12 | e5:5 e6:6 | black | black | +5 | 919 | 982 |
| 13 | a5:1 e5:5 | red | red | +3 | 966 | 992 |
| 14 | a5:1 e5:5 | black | black | +7 | 915 | 984 |
| 15 | c7:3 g3:3 | red | red | +12 | 922 | 915 |
| 16 | c7:3 g3:3 | black | black | +8 | 915 | 981 |
| 17 | b2:1 h8:1 | red | red | +11 | 963 | 920 |
| 18 | b2:1 h8:1 | black | black | +5 | 917 | 982 |
| 19 | d4:2 f6:2 | red | red | +8 | 958 | 917 |
| 20 | d4:2 f6:2 | black | black | +5 | 917 | 982 |

### Mixed 1:1, cpuct 1.5

| # | opening | ONNX | winner | margin | ONNX ms | main ms |
|---:|---|---|---|---:|---:|---:|
| 1 | (empty) | red | red | +4 | 920 | 917 |
| 2 | (empty) | black | draw | -0 | 909 | 976 |
| 3 | e5:5 | red | red | +1 | 961 | 919 |
| 4 | e5:5 | black | draw | -0 | 957 | 977 |
| 5 | e5:5 a5:1 | red | red | +1 | 955 | 921 |
| 6 | e5:5 a5:1 | black | red | -1 | 900 | 951 |
| 7 | a1:1 i9:1 | red | red | +3 | 965 | 925 |
| 8 | a1:1 i9:1 | black | red | -2 | 900 | 952 |
| 9 | c3:2 g7:2 | red | red | +1 | 958 | 917 |
| 10 | c3:2 g7:2 | black | black | +2 | 908 | 976 |
| 11 | e5:5 e6:6 | red | black | -1 | 956 | 916 |
| 12 | e5:5 e6:6 | black | black | +1 | 904 | 972 |
| 13 | a5:1 e5:5 | red | red | +4 | 954 | 917 |
| 14 | a5:1 e5:5 | black | black | +2 | 956 | 982 |
| 15 | c7:3 g3:3 | red | red | +1 | 955 | 918 |
| 16 | c7:3 g3:3 | black | draw | -0 | 901 | 976 |
| 17 | b2:1 h8:1 | red | red | +4 | 965 | 919 |
| 18 | b2:1 h8:1 | black | black | +1 | 900 | 969 |
| 19 | d4:2 f6:2 | red | red | +3 | 897 | 911 |
| 20 | d4:2 f6:2 | black | red | -4 | 904 | 974 |

## Notes

- All four rows use the same ONNX binary and model, the same ten openings, and
  the same 1000 ms clock; only the mainline utility/cpuct changes.
- The pure-score row is 19-1-0 **for ONNX** (mainline 0-1-19).  With only 20
  games, the exact score is still a small-sample number, but it is far outside
  the spread of the other variants.
- The cpuct 1.5 row is 4-3-13 for the mainline, versus 4-5-11 at cpuct 0.25:
  two draws became losses, while the average margin improved slightly from -1.15
  to -1.00.  The score is lower; it is not a clean upgrade.
- All "By opening" tables below are ONNX W-L-D, not mainline W-L-D.
- These are not Elo measurements and the fixed opening set is correlated.
- The direction agrees with the server FINDINGS: mixed is far ahead of pure
  score, and cpuct 0.25 is ahead of 1.5.  This 20-game set can show the first
  gap; it cannot resolve a ~50 Elo difference in the second.
