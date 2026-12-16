# gen_022 pure win-loss vs ONNX — fixed progressive-root binary

Date: 2026-12-07.  A=1, nopass, 10 openings × 2 colours, both engines CUDA.
Mainline: `gen_022`, pure win-loss, `cpuct=0.25`.  This run uses the rebuilt
engine that contains commit `44b3148` (progressive root opening for every
command).  The earlier `4-0-16` and `4-3-13` rows came from a stale binary and are
discarded.

## Settings and binaries

- Main engine: `build-cuda/shuyi_engine.exe`
  - sha256 `5152ca39ad182c6ed3cfc88716e8dfc9f3d0d832f75e68182e2a1605a3884daf`
  - commit `44b3148` built at 11:55
- Main model: `runs/training/tf2-b4c128nbt-nopass-20261204/gen_022/models/tf2-b4c128nbt-s850859-d14305071.bin`
  - sha256 `d621c4d8eb8565a75bcb8b7b025a6a1fa9a8d8598fe1a9b5b190e9b1a531666c`
  - `a_input=1`
- ONNX engine: `numerith_onnx/build/numerith_onnx_engine.exe`
  - sha256 `3e8f11c929e88be368c7c6331ce5fe8f9df593985b79a454b4d6c07059bdce58`
- ONNX model: `numerith_onnx/model/numerith_fp32.onnx`
  - sha256 `efbc60fa63dd7079c083c70d3cde2555a0113534ee7bc384a474d24eefe7ac4a`

```ini
search.utility = winloss
search.cpuct   = 0.25
```

No `search.root_width` override.  The clock path now starts at 8 root moves and
widens by spent visits, capped by `search.root_children=64`.

## Visits are not the problem

Bench on the same machine, same binaries:

| engine | bench 64 | bench 256 | bench 512 |
|---|---:|---:|---:|
| mainline gen_022 | 359.6 vps | 396.3 vps | **402.5 vps** |
| ONNX | 53.4 vps | 78.3 vps | **78.5 vps** |

Mainline is about **5.1× faster**.  Direct `genmove`:

| command | visits | wall |
|---|---:|---:|
| mainline `genmove red 64` | **64** | 213 ms |
| mainline `genmove red 0` with 1000 ms | **376** | 1000 ms |
| ONNX `genmove red 64` | **64** | 972 ms |
| ONNX `genmove red 0` with 1000 ms | **77** | 1010 ms |

So the clock really does search more.  The time search's root grew to 23 moves
at 376 visits (debug: `opened=23`, not 64), while the 64-visit search has 8.

## Is the 64-visit match actually 64 visits?

Yes — the budget is 64 new simulations per move, but the `visits` field in the
protocol is the **root node's total visits**, which includes the subtree carried
over from the previous move.  It is not a per-move counter.

I reran the 64-visit match with per-move visit logging.  Each side has 523 move
records:

| reported root visits | mainline | ONNX |
|---|---:|---:|
| 0 (exact endgame solver) | 51 | 51 |
| 64 | 122 | 151 |
| 65 | 333 | 167 |
| >65 (tree reuse) | 17 | 154 |

The 51 zeros are the six-stone exact-endgame moves, where the solver returns a
move with `visits=0` on both sides.  The 65s are a root child that already had
one visit before it became the new root, plus 64 new simulations; values above
65 are larger inherited subtrees.  The harness sends `genmove <side> 64` on
every move, and both engines receive the same 64-simulation budget.

The logged match reproduced the same result: **ONNX 10-7-3, mainline 3-7-10,
score 0.675.**  So the same-visits data is not a mislabelled per-move count.

## Result

| condition | mainline W-D-L | mainline score | mainline avg margin | ONNX W-D-L | ONNX score |
|---|---:|---:|---:|---:|---:|
| 64 visits | 3-7-10 | 0.325 | -0.80 | 10-7-3 | 0.675 |
| 1000 ms, run 1 | 4-2-14 | 0.250 | -1.30 | 14-2-4 | 0.750 |
| 1000 ms, run 2 | 2-5-13 | 0.225 | -0.75 | 13-5-2 | 0.775 |
| 1000 ms, combined (40) | 6-7-27 | 0.2375 | — | 27-7-6 | 0.7625 |

The 64-visit result reproduces 3-7-10 on the fixed binary.  The clock result is
reproducibly worse across two independent 20-game runs: 4-2-14 and 2-5-13,
combined 6-7-27 (0.2375).  This is not a single bad game or a visit-count typo.

The remaining explanation is search shape/parameters, not visit count:
at 376 visits the clock root is 23 moves wide, while 64 visits is 8.  Pinning
`root_width=8` at 1000 ms gave 4-3-13 (0.275), which closes about half of the
combined gap; the rest is still about 1–2 games.  A wider root at higher visits
and `cpuct=0.25` is not better in this sample.
