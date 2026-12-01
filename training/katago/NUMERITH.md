# Vendored KataGo trainer

Upstream: KataGo `master`, tarball downloaded 2026-12-01,
sha256 `c396163f9ce20dcf…` (MIT, `LICENSE` alongside).
Copied verbatim from `python/`: the `katago/` package, `train.py`, `shuffle.py`.

**Never edit a vendored file to change a training choice.** The point of porting
instead of reimplementing is that loss weights, head widths, normalisation,
surprise weighting and the data pipeline stay upstream, so a future `git pull`
of KataGo is still meaningful. The only edits allowed are the game-shape ones
listed below, and they must keep the upstream (Go) behaviour bit-identical.

## The four edits

| file | what changed | why | guard |
| --- | --- | --- | --- |
| `katago/train/modelconfigs.py` | added `get_policy_per_cell`, `get_policy_len`, `numerith_config` (appended at end of file) | one cell holds 9 actions, not 1 | defaults to 1 |
| `katago/train/model_pytorch.py` | `PolicyHead`: `conv2p` emits `num_policy_outputs * policy_per_cell` channels; forward masks per cell and interleaves the action axis so the flat index is `cell*9 + number-1` | same | `policy_per_cell == 1` takes the original code path |
| `katago/train/data_processing_pytorch.py` | `apply_symmetry_policy` takes `policy_per_cell`; callers pass it | a symmetry rotates cells, never the number axis | default 1 |
| `katago/train/metrics_pytorch.py` | `policymask` repeats the per-cell mask `policy_per_cell` times before masking the flat action axis | otherwise all but the first action of each cell look illegal | `policy_per_cell > 1` only |

`git diff` against upstream should show exactly these four files plus the new
`numerith/` package and `NUMERITH.md`.

## Our side (`numerith/`)

| module | what it does |
| --- | --- |
| `spec.py` | game shape and the `globalTargetsNC` channel indices the loss reads |
| `features.py` | 22 bit planes + 19 globals, bit-packed exactly as the loader unpacks them |
| `to_npz.py` | SYSELF4 shard → the six npz arrays the trainer consumes |

Feature layout is documented in `features.py`; plane 0 must stay the all-ones
on-board mask because `metrics_pytorch` derives its mask (and therefore the
policy/value/ownership masking) from it.

## Targets: what is filled, what is deliberately zero

`to_npz.py` fills only what SYSELF4 already records and sets an explicit **zero
loss weight** on everything else, so a wrong convention cannot quietly corrupt
training:

| target | status |
| --- | --- |
| main value `{win, loss, noresult}` | filled from the stored result, weight 1 |
| main score mean | filled from the stored final margin |
| score belief (282 bins) | one-hot at `score + 141` |
| three auxiliary value horizons | weight 0 — needs per-ply MCTS values the C++ writer does not record yet |
| ownership / scoring / lead / future-position | weight 0 |

Open question to settle when the C++ writer lands: the exact on-disk dtype and
scale of `scoreDistrN` and `valueTargetsNCHW` in upstream's `trainingwrite.cpp`
(the loader casts both to float, so any numeric dtype round-trips, but the
`/100.0` and `/120.0` scales in `metrics_pytorch` should be confirmed against it).

## Tests

```bash
python training/tests/test_katago_port.py      # or: python -m pytest training/tests -q
```

Seven checks: flat policy index convention, all 15 head shapes, per-cell mask
reaching all 9 actions, symmetry moving cells but not numbers, feature plane 0
being the mask, shard → npz → **upstream loader** → model → masked cross entropy
round-trip, and a regression guard that a Go-shaped b6c96 config (pos_len 19) is
untouched.
