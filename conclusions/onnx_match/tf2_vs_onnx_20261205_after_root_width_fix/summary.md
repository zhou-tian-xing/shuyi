# tf2-b4c128nbt vs Numerith ONNX — after the ONNX root-width fix

Date: 2026-12-05. A=1, nopass, 10 openings × 2 colours, both engines CUDA.
This replaces the `tf2_vs_onnx_20261205_after_genmove_fix` numbers: those were
still using the ONNX root width that was sized from the *requested* budget.

## The bug on the ONNX side

The ONNX search had the same class of bug as the mainline root-width change
(`b04ce6a`), but in a worse form:

```cpp
// before
if (visitLimit <= 0) return ceiling;       // clock search: 64
return clamp(max(16, visitLimit / 8), 1, ceiling);
```

- A 64-visit move created **16** root edges.
- A 100-visit move also created **16** root edges.
- A clock move has `visitLimit == 0`, so it created the full **64** root edges.

Every edge must receive one network forward before PUCT can compare anything.
On this laptop a 1000 ms ONNX move reaches about **54 visits**, so the old clock
branch did not "waste some" of the budget: all 54 visits opened a different root
move, and none was a PUCT revisit.  That is the "100 visits all spent expanding
bad moves" shape.

Measured on the empty board, old vs new:

| budget | old root edges | old root shape | old best visits | new root edges | new root shape | new best visits |
|---|---:|---|---:|---:|---|---:|
| 100 visits | 16 | 12 cells | 15 | **8** | **8 cells** | **44** |
| 1000 ms (54 visits) | 64 | 54 one-visit edges | 1 | **8** | **8 cells** | **13** |

## The fix

`numerith_onnx/src/score_mcts.cpp` now uses the mainline shape:

- open **8** root moves;
- open one more per **16 visits actually spent**, capped by `rootWidth` (64);
- the same rule applies to visit and clock budgets;
- take the best move of each cell before a second number on the same cell.  The
  policy indexes `(cell, number)`, and on an empty board the top eight priors were
  eight numbers on `a1`; without this, "eight root moves" would still mean one
  square.  The opening is eight cells.

A second, independent failure surfaced in the first clock retry: a 1000 ms search
could expire after its first forward, when the root had been expanded but no root
child existed.  `genmove` then replied `no legal move` even though the position
was fine.  The search now always performs at least two simulations (one to expand
the root, one to create a child) before it will honour a time limit.  A 1 ms
`genmove` now returns a legal move after two visits; regression tests cover both
this and the 100-visit root shape.

## Binaries and settings

- Main engine: `build-cuda/shuyi_engine.exe`
  - sha256 `daa8cc9216e9e4c0611515ebfa7955f0a3c0c9637018470f3953e9c08f8698c1`
- Main model: `runs/training/tf2-b4c128nbt-nopass-20261204/gen_016/models/tf2-b4c128nbt-s671307-d11282604.bin`
  - sha256 `1bd0875b468316659e7efb6d13412f9d51c3bbe1e9b9908caae9a48ae1ff9a1c`
- ONNX engine: `numerith_onnx/build/numerith_onnx_engine.exe`
  - sha256 `3e8f11c929e88be368c7c6331ce5fe8f9df593985b79a454b4d6c07059bdce58`
- ONNX model: `numerith_onnx/model/numerith_fp32.onnx`
  - sha256 `efbc60fa63dd7079c083c70d3cde2555a0113534ee7bc384a474d24eefe7ac4a`

Search settings are unchanged: main `search.utility=mixed`,
`utility.winloss=1.0`, `utility.score=1.0`, `utility.score_scale=3.0`,
`cpuct=1.7`; ONNX score-only PUCT, `cpuct=0.25`.  A=1.

## Result

| condition | games | ONNX W-D-L | score | avg ONNX margin | ONNX ms/move | main ms/move |
|---|---:|---:|---:|---:|---:|---:|
| 64 visits | 20 | **12-6-2** | **0.750** | +1.90 | 923 | 230 |
| 1000 ms | 20 | **11-3-6** | **0.625** | +1.10 | 926 | 953 |

At 64 visits ONNX still leads, but by less than before and with more draws.  At
1000 ms it now leads rather than trailing: the old 9-1-10 became 11-3-6.

## Compared with the previous (post-genmove-fix) match

| condition | old ONNX W-D-L | old score | old margin | new ONNX W-D-L | new score | new margin |
|---|---:|---:|---:|---:|---:|---:|
| 64 visits | 15-2-3 | 0.800 | +1.90 | 12-6-2 | 0.750 | +1.90 |
| 1000 ms | 9-1-10 | 0.475 | -0.25 | 11-3-6 | 0.625 | +1.10 |

The 64-visit mean margin is identical; the score moved by 0.05, and the extra
draws are within the noise of a 20-game opening-paired sample.  The clock result
moved much more, which is exactly where the old width was consuming the whole
search: 64 root edges against ~54 visits.

## By opening

### 64 visits

| opening | ONNX W-L-D | margins |
|---|---:|---|
| (empty) | 1-0-1 | +4, -0 |
| e5:5 | 1-1-0 | -1, +5 |
| e5:5 a5:1 | 1-0-1 | +0, +2 |
| a1:1 i9:1 | 0-0-2 | +0, -0 |
| c3:2 g7:2 | 1-0-1 | +1, -0 |
| e5:5 e6:6 | 1-0-1 | +5, -0 |
| a5:1 e5:5 | 2-0-0 | +1, +5 |
| c7:3 g3:3 | 1-1-0 | -2, +1 |
| b2:1 h8:1 | 2-0-0 | +4, +8 |
| d4:2 f6:2 | 2-0-0 | +4, +1 |

### 1000 ms

| opening | ONNX W-L-D | margins |
|---|---:|---|
| (empty) | 2-0-0 | +2, +5 |
| e5:5 | 0-1-1 | -4, -0 |
| e5:5 a5:1 | 2-0-0 | +2, +4 |
| a1:1 i9:1 | 1-1-0 | +4, -1 |
| c3:2 g7:2 | 0-2-0 | -3, -2 |
| e5:5 e6:6 | 2-0-0 | +6, +3 |
| a5:1 e5:5 | 1-0-1 | +0, +2 |
| c7:3 g3:3 | 1-1-0 | +2, -2 |
| b2:1 h8:1 | 1-1-0 | -1, +2 |
| d4:2 f6:2 | 1-0-1 | +0, +3 |

## All games

### 64 visits

| # | opening | ONNX | winner | margin | ONNX ms | main ms |
|---:|---|---|---|---:|---:|---:|
| 1 | (empty) | red | red | +4 | 915 | 227 |
| 2 | (empty) | black | draw | -0 | 971 | 244 |
| 3 | e5:5 | red | black | -1 | 924 | 208 |
| 4 | e5:5 | black | black | +5 | 837 | 224 |
| 5 | e5:5 a5:1 | red | draw | +0 | 874 | 194 |
| 6 | e5:5 a5:1 | black | black | +2 | 820 | 217 |
| 7 | a1:1 i9:1 | red | draw | +0 | 878 | 197 |
| 8 | a1:1 i9:1 | black | draw | -0 | 898 | 232 |
| 9 | c3:2 g7:2 | red | red | +1 | 1753 | 389 |
| 10 | c3:2 g7:2 | black | draw | -0 | 1025 | 250 |
| 11 | e5:5 e6:6 | red | red | +5 | 935 | 250 |
| 12 | e5:5 e6:6 | black | draw | -0 | 819 | 219 |
| 13 | a5:1 e5:5 | red | red | +1 | 888 | 196 |
| 14 | a5:1 e5:5 | black | black | +5 | 833 | 221 |
| 15 | c7:3 g3:3 | red | black | -2 | 886 | 202 |
| 16 | c7:3 g3:3 | black | black | +1 | 804 | 222 |
| 17 | b2:1 h8:1 | red | red | +4 | 886 | 236 |
| 18 | b2:1 h8:1 | black | black | +8 | 847 | 228 |
| 19 | d4:2 f6:2 | red | red | +4 | 887 | 233 |
| 20 | d4:2 f6:2 | black | black | +1 | 777 | 211 |

### 1000 ms

| # | opening | ONNX | winner | margin | ONNX ms | main ms |
|---:|---|---|---|---:|---:|---:|
| 1 | (empty) | red | red | +2 | 953 | 923 |
| 2 | (empty) | black | black | +5 | 900 | 980 |
| 3 | e5:5 | red | black | -4 | 950 | 926 |
| 4 | e5:5 | black | draw | -0 | 899 | 975 |
| 5 | e5:5 a5:1 | red | red | +2 | 950 | 918 |
| 6 | e5:5 a5:1 | black | black | +4 | 898 | 977 |
| 7 | a1:1 i9:1 | red | red | +4 | 953 | 920 |
| 8 | a1:1 i9:1 | black | red | -1 | 904 | 981 |
| 9 | c3:2 g7:2 | red | black | -3 | 952 | 924 |
| 10 | c3:2 g7:2 | black | red | -2 | 896 | 962 |
| 11 | e5:5 e6:6 | red | red | +6 | 954 | 920 |
| 12 | e5:5 e6:6 | black | black | +3 | 898 | 980 |
| 13 | a5:1 e5:5 | red | draw | +0 | 953 | 919 |
| 14 | a5:1 e5:5 | black | black | +2 | 899 | 984 |
| 15 | c7:3 g3:3 | red | red | +2 | 951 | 991 |
| 16 | c7:3 g3:3 | black | red | -2 | 896 | 980 |
| 17 | b2:1 h8:1 | red | black | -1 | 954 | 922 |
| 18 | b2:1 h8:1 | black | black | +2 | 912 | 981 |
| 19 | d4:2 f6:2 | red | draw | +0 | 953 | 916 |
| 20 | d4:2 f6:2 | black | black | +3 | 900 | 975 |

## Checks

- `ctest --test-dir numerith_onnx/build --output-on-failure`: **2/2 passed**.
- `testRootWidening`: 100 visits leave 8 root moves, 8 visited, 8 distinct cells.
- `testMinimumSearch`: a 1-visit request still returns a legal move (the search
  performs the two simulations needed to create a root child).
- Direct protocol check: `set_time 1; genmove red 0` returns `h2 9` after two
  visits instead of `no legal move`.
- Direct 100-visit check: 8 root cells, best move `b8:9` with 44 visits (before
  the fix: 12 root cells, best 15 visits).

## Notes

- The first clock retry aborted in game 3 with ONNX `no legal move` at ply 6.
  That was the one-simulation/time-expiry path above, not the root width.  The
  `time_retry` directory is the clean 20-game run after the guard.
- The 64-visit condition was run twice: 11-7-2 on the root-fix build, then 12-6-2
  on the final binary after the minimum-two-simulation guard.  The guard is inert
  at 64 visits; the one-game difference is normal variance.
- 20 games on 10 fixed openings is not an Elo measurement.  The useful signal is
  the direction and the root-shape change, not the third decimal of the score.
