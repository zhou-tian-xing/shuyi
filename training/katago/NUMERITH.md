# Vendored KataGo trainer

> **2026-12-01 定位**：这套 vendored KataGo 训练栈**不是主线**。主线保持数弈自定义架构与
> 自定义训练器（`training/train_model.py` 产出的 `SHUYINN*.bin`）；ONNX 只作为引擎侧的推理通道
> （外部模型能在 engine 上用 CUDA EP 跑起来即可）。本文件的工作保留为可用实验与规格参考。

Upstream: KataGo `master`, tarball downloaded 2026-12-01,
sha256 `c396163f9ce20dcf…` (MIT, `LICENSE` alongside).
Copied from `python/`: the `katago/` package, `muon/`, `train.py`, `shuffle.py`.

**Never edit a vendored file to change a training choice.** The point of porting
instead of reimplementing is that loss weights, head widths, normalisation,
surprise weighting and the data pipeline stay upstream, so a future update of
KataGo is still meaningful. The only edits allowed are the game-shape ones
listed below, and they must keep the upstream (Go) behaviour bit-identical.

## The six edits

| file | what changed | why | guard |
| --- | --- | --- | --- |
| `modelconfigs.py` | added `get_policy_per_cell`, `get_policy_len`, `numerith_config`; registered `<kind>-9num` names in `config_of_name` | one cell holds 9 actions | defaults to 1 |
| `model_pytorch.py` | `PolicyHead`: `conv2p` emits `num_policy_outputs * policy_per_cell` channels; forward masks per cell and interleaves the action axis so the flat index is `cell*9 + number-1` | same | `policy_per_cell == 1` takes the original path |
| `data_processing_pytorch.py` | `apply_symmetry_policy` takes `policy_per_cell`; callers pass it | a symmetry rotates cells, never the number axis | default 1 |
| `metrics_pytorch.py` | `policymask` repeats the per-cell mask before masking the flat action axis; `self.policy_len` from `get_policy_len`; imports `modelconfigs` | otherwise only the first action of each cell looks legal, and the policy-shape assert fails | `policy_per_cell > 1` only |

`git diff` against upstream should show exactly these four files plus the new
`numerith/` package, `muon/` (a dependency of `train.py`), and this file.

## Our side (`numerith/`)

| module | what it does |
| --- | --- |
| `spec.py` | game shape and the `globalTargetsNC` channel indices the loss reads |
| `features.py` | 22 bit planes + 19 globals, bit-packed exactly as the loader unpacks them |
| `to_npz.py` | SYSELF4 shard → the six npz arrays, plus the sidecar/manifest files `train.py` waits for |
| `export_onnx.py` | checkpoint or fresh model → ONNX, with a PyTorch-vs-ONNX-Runtime parity check |

Feature layout is documented in `features.py`; plane 0 must stay the all-ones
on-board mask because `metrics_pytorch` derives its mask (and therefore the
policy/value/ownership masking) from it.

## Run it

```bash
# 1. shards -> npz.  train.py wants: <datadir>/train.json  +  <datadir>/train/*.npz  +  <datadir>/val/*.npz
python -m numerith.to_npz --data runs/training/<run>/gen_000/<shard>.dat \
    --out <datadir>/train/shard_00.npz --manifest <datadir>/train.json --a 0.5
python -m numerith.to_npz --data <val shard>.dat --out <datadir>/val/shard_00.npz

# 2. train (PYTHONPATH must expose the vendored package)
PYTHONPATH=training/katago python training/katago/train.py \
    -traindir <rundir> -datadir <datadir> -pos-len 9 -batch-size 256 \
    -model-kind b6c96-9num -samples-per-epoch <N> -no-compile

# 3. export
PYTHONPATH=training/katago python -m numerith.export_onnx \
    --checkpoint <rundir>/checkpoint.ckpt --out model.onnx --check
```

`-no-compile` is only needed on a GPU that Triton refuses (the laptop MX350 is
compute 6.1); on a supported card leave it off.

A verified smoke run on the development laptop (synthetic data, 64 train rows,
1 epoch, CPU): `p0loss = 6.598` (≈ ln 730, i.e. a chance-level policy on a fresh
model), `vloss = 1.20`, `sdregloss = 0.60`, `tdvloss* = oloss = sloss = 0` —
the zero-weight targets really are zero. Checkpoint
`policy_head.conv2p.weight` is `(54, 32, 1, 1)` = 6 policy outputs × 9 numbers.

## ONNX contract

| | |
| --- | --- |
| inputs | `binaryInputNCHW` float32 `[N,22,9,9]` (plane 0 = on-board mask), `globalInputNC` float32 `[N,19]` |
| outputs | `policy` `[N,6,730]`, `value_winloss` `[N,3]`, `td_value_winloss` `[N,3,3]`, `td_score` `[N,3]`, `ownership` `[N,1,9,9]`, `scoring` `[N,1,9,9]`, `futurepos` `[N,2,9,9]`, `seki` `[N,4,9,9]`, `scoremean` `[N]`, `scorestdev` `[N]`, `lead` `[N]`, `variance_time` `[N]`, `shortterm_value_error` `[N]`, `shortterm_score_error` `[N]`, `scorebelief` `[N,282]` |
| batch axis | dynamic (traced at 1, checked at 2) |
| parity | PyTorch vs ONNX Runtime, all 15 heads, worst `\|Δ\| = 4.8e-06` on the smoke model |

The policy axis is `cell*9 + number-1` followed by the pass slot; legal-move
masking is the caller's job (the graph already pushes off-board cells to -5000).

The C++ engine consumes this contract directly: `numerith_onnx` detects it by the
input names (`binaryInputNCHW`/`globalInputNC`), reads `policy` (channel 0, first
729 entries), `scoremean` and `value_winloss`, and treats `scoremean/10` as the
search's score unit while applying A itself.  `set_a` reaches the network because
the encoder writes A into global 0 and the session is rebuilt on `set_a`;
`capabilities` reports `a_input=1` for these models.

Parity measured on the start position (the one encoding both sides can build
without rules logic): C++ `score10 = -0.337409` against Python `-0.337409`
(6 dp), same policy argmax (cell 9, number 4).

## Targets: what is filled, what is deliberately zero

`to_npz.py` fills only what SYSELF4 already records and sets an explicit **zero
loss weight** on everything else, so a wrong convention cannot quietly corrupt
training:

| target | status |
| --- | --- |
| main value `{win, loss, noresult}` | filled from the stored result, weight 1 |
| main score mean | filled from the stored final margin |
| score belief (282 bins) | one-hot at `score + 141` |
| three auxiliary value horizons | **filled** from SYSELF5 per-turn root values (see below); score channel carries the final margin |
| ownership / scoring / lead / future-position | weight 0 |

`to_npz` decides from the shard itself: a v5 shard turns the horizon heads on
(`globalTargetsNC[:,24] = 0`), a v4 shard leaves them at weight 0 rather than
learning from a value that was never recorded.

### Short-horizon value targets (v5)

KataGo's target for turn `t` and horizon `lambda` is

    (1-lambda) * sum_{t' >= t} value(t') * lambda^(t'-t)

which telescopes into a backward recursion: start from the game outcome and fold
each earlier turn in with `lambda * rootValue(t) + (1-lambda) * acc`.  The three
lambdas are `1/(1+area*0.176)`, `1/(1+area*0.056)`, `1/(1+area*0.016)` with
`area = 81`, i.e. roughly the next 50 / 16 / 6 turns at 19x19 scale.

`SYSELF5` exists only to carry `rootValue`: the search's own root value at the
moment the move was chosen, from the mover's point of view (the visit-weighted
mean of the root edges' accumulated values).  It is 4 bytes per row on top of
v4; every older reader keeps working because v4 shards are unchanged.

The TD *score* horizons stay off: the shard records no per-turn score estimate,
so that channel would only relearn the final margin.

Open question to settle when the C++ writer lands: the exact on-disk dtype and
scale of `scoreDistrN` and `valueTargetsNCHW` in upstream's `trainingwrite.cpp`
(the loader casts both to float, so any numeric dtype round-trips, but the
`/100.0` and `/120.0` scales in `metrics_pytorch` should be confirmed against it).

## Tests

```bash
python training/tests/test_katago_port.py      # or: python -m pytest training/tests -q
```

Nine checks: flat policy index convention, all 15 head shapes, per-cell mask
reaching all 9 actions, symmetry moving cells but not numbers, feature plane 0
being the mask, shard → npz → **upstream loader** → model → masked cross entropy,
the `to_npz` CLI writing shard + sidecar + manifest, ONNX export parity, and a
regression guard that a Go-shaped b6c96 config (pos_len 19) is untouched.
