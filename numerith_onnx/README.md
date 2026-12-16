# numerith_onnx — isolated ONNX score-network route

This folder is a self-contained experiment: it runs the external **Numerith
FP32 ONNX** network as an engine, without touching the main engine's SHUYINN
`.bin` model format, protocol session or UI model discovery.

The model was moved here from the repository root:

```
numerith_onnx/model/numerith_fp32.onnx
sha256 efbc60fa63dd7079c083c70d3cde2555a0113534ee7bc384a474d24eefe7ac4a
```

The model and `onnxruntime.dll` are intentionally outside the repository's git
story for now (see `.gitignore`). `numerith_onnx/` is not referenced by the
umbrella `CMakeLists.txt`.

## What runs

* `numerith_onnx_engine.exe` — a protocol-v2 engine (`protocol/ENGINE_PROTOCOL.md`)
  with score-based PUCT, `cpuct = 0.25` by default.
* `numerith_onnx_backend` — a batched ONNX Runtime C-API wrapper.  It loads
  `onnxruntime.dll` dynamically at runtime, so a missing DLL is a clean error,
  not a link failure.
* `numerith_onnx_tests.exe` — encoding, legal-policy, batch, symmetry, search,
  exact-endgame and backprop-sign checks.

The exact endgame solver (`engine/src/endgame.cpp`) and the rules (`core/`) are
reused.  The protocol serializer is compiled from the main engine through
`src/protocol_json_bridge.cpp`; the engine front end itself is new because it
must accept `.onnx` models.

## Model contract

As specified by the model's author:

| tensor | shape | meaning |
|---|---|---|
| `binary` | int32 `[B,81]` | fixed board order, never rotated by side.  empty = 0, side-to-move's number `n` = `n`, opponent's `n` = `9+n`.  The model expands this into the 18-channel multihot internally; callers must send integers. |
| `overall` | float `[B,19]` | current margin (own − opponent)/10, own remaining 1..9 /2, opponent remaining 1..9 /2.  No komi. |
| `policy` | float `[B,729]` | logits; index = `cell*9 + number-1`.  The caller softmaxes over **legal moves only**. |
| `value_score10` | float `[B,1]` | ×10 = predicted terminal margin from the side to move, **not** a win rate, no komi. |

Implementation notes:

* `cell = y*9 + x`, with `a1 = 0` (the same indexing as `core/`).  The published
  model is exactly D4-symmetric (the test suite verifies this on all eight
  transforms), so the board orientation is not ambiguous in practice.
* `src/onnx_net.cpp::encodeFeatures` is the only place the tokens are built.
* The policy is never treated as a probability vector before the legal-move
  softmax; the model's own max-subtraction is just a numerical stabilizer.
* The model's margin is raw (no komi).  The engine adds `A` outside the network
  for display and terminal comparison, because the model has no A input
  (`a_input=0`).

## Search

`src/score_mcts.cpp` is a small PUCT tree, not a fork of the main MCTS:

* Q is the expected total margin in points, divided by 10 (the same unit as
  `value_score10`).  `cpuct = 0.25` is therefore in score/10 units.
* Terminal nodes contribute their exact margin (`raw + A`, side-to-move
  perspective).  `A` is folded into the network leaf score the same way, so
  sampled and exact values share one scale.
* A leaf is evaluated once per simulation (one ONNX forward).  The root opens
  eight moves and one more per sixteen visits spent (capped by `rootWidth`); the
  inner width is fixed.  The opening takes the best move of each cell before a
  second number on the same cell, so eight open moves are eight cells rather than
  eight numbers on one square.  Opening the whole requested width up front made a
  short search spend its budget on one-visit leaves instead of a tree.
* At `exactEndgamePlies` (6) stones remaining, the exact negamax solver takes
  over and returns every legal move's exact margin with `visits=0`, `proven=true`.
* The protocol's `winrate` field is a display transform only:
  `1/(1+exp(-score/4))`.  It is never used by the search and is not a trained
  win-rate head.
* `set_cpuct <value>` is a protocol extension; `capabilities` reports the current
  value.

## Build

The route currently builds on Windows with the MinGW toolchain used by the rest
of the repository:

```bash
cmake -S numerith_onnx -B numerith_onnx/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=E:/MinGW64/bin/c++.exe
cmake --build numerith_onnx/build -j 8
ctest --test-dir numerith_onnx/build --output-on-failure
```

ONNX Runtime is vendored under `runtime/`:

* `runtime/onnxruntime.dll` (1.22.0, win-x64 **GPU** build, 13 MB,
  sha256 `8c934c01…daa338`).
* `runtime/onnxruntime_providers_cuda.dll` (322 MB, CUDA EP,
  sha256 `0f32c09d…b8bd1`) and `runtime/onnxruntime_providers_shared.dll`
  (sha256 `3b53c353…6d9d9`).
* `runtime/include/onnxruntime_c_api.h` (the matching 1.22 C API header).
* MIT license in `runtime/LICENSE-ONNXRUNTIME`.

The CUDA EP is built against CUDA 12.x and cuDNN 9; this machine's
CUDA 12.4 + cuDNN 9.1 was enough.  The provider DLL stays next to
`onnxruntime.dll`, and the loader uses an absolute path with
`LOAD_WITH_ALTERED_SEARCH_PATH` so Windows finds it.  ORT 1.32's GPU package
targets CUDA 13; 1.22 is the last line that matches the installed CUDA 12.4.

The DLLs are git-ignored (they are data, not source).  If they are missing,
restore them from NuGet
`Microsoft.ML.OnnxRuntime.Gpu.Windows` 1.22.0 (win-x64) and keep
`onnxruntime.dll`, `onnxruntime_providers_cuda.dll` and
`onnxruntime_providers_shared.dll` together in `runtime/`.

The DLL is looked up, in order, at `--runtime`, the model directory's parent
`runtime/`, the model directory itself, the executable's directory, its parent's
`runtime/`, the current directory, `numerith_onnx/runtime/`, and finally the
source-tree path compiled into the binary.  A deployment can simply put
`onnxruntime.dll` and the provider DLLs next to the engine and
`model/numerith_fp32.onnx` under it.  The win-x64 ORT DLL is MSVC-built; a clean
machine may also need the Microsoft Visual C++ 2015–2022 redistributable.

## Run

```bash
numerith_onnx/build/numerith_onnx_engine.exe
```

Options:

```
--model <path>     default: model/numerith_fp32.onnx (also found via
                   NUMERITH_ONNX_MODEL or next to the executable)
--runtime <dir>    directory containing onnxruntime.dll
--visits <n>       default visit budget (64)
--cpuct <value>    PUCT constant in score/10 units (0.25)
--a <value>        A value (0.5, the nopass default)
--ruleset <name>   classic | blocking | nopass (default nopass)
--threads <n>      ONNX Runtime intra-op threads (default 4; also
                   NUMERITH_ONNX_THREADS)
--backend <name>   cuda | cpu | auto (default auto: CUDA when available,
                   CPU fallback otherwise)
```

Protocol commands are the v2 set (`protocol_version`, `capabilities`,
`boardsize`, `ruleset`, `clear_board`, `play`, `genmove`, `analyze`, `stop`,
`set_model`, `set_engine`, `set_backend`, `set_visits`, `set_time`, `set_a`,
`bench`, `selfplay`, `quit`) plus `set_cpuct`.  `set_model` accepts an `.onnx`
path; `set_backend` accepts `cuda`, `cpu` or `auto` (`onnx` is an alias for
`auto`).  `capabilities` reports `cuda=1 backend=cuda` when the CUDA EP session
is active, and `cuda=0 backend=cpu` after a CPU fallback/selection.

Because `analyze`/`genmove` stream asynchronously, use a client that keeps the
process alive:

```python
import sys
sys.path.insert(0, "protocol/tests")
from engine_client import EngineProcess

with EngineProcess("numerith_onnx/build/numerith_onnx_engine.exe") as engine:
    print(engine.command("capabilities").text)
    print(engine.command("genmove red 64").text)
```

or `python numerith_onnx/tests/protocol_smoke_onnx.py numerith_onnx/build/numerith_onnx_engine.exe`.

## Measured on the development laptop

| item | CPU EP | CUDA EP (MX350) |
|---|---:|---:|
| one forward, batch 1 | ≈ 20–30 ms | ≈ 13–19 ms |
| MCTS throughput | ≈ 28–34 visits/s | ≈ 53–76 visits/s |
| 64-visit move | ≈ 2–2.5 s | ≈ 1.2 s |
| batch 4 / 8, per sample | ≈ 18–23 ms | not measured |

The model is 18.6 M parameters and the trunk is 384-wide with 10 blocks, so this
is expected on a laptop.  The backend already exposes `evaluateBatch`; the search
is sequential and would need leaf batching to use it.  The CUDA EP gives about
2× here; the 2 GiB MX350 and batch-1 launch overhead keep it from being more.

## Match against the strongest mainline model (2026-12-01)

`tools/match_mainline.py` drives both binaries over the line protocol, owns the
nopass rules in Python, swaps colours across three fixed openings, and records
the exact C++-verified final score.  The mainline side was the leaderboard #1
model `b10c128-s403675-d4343942` on CUDA; at that time this route only had
the CPU EP, with `cpuct = 0.25`, `A = +0.5`, both sides under the same control.
The CPU EP result is therefore a handicap; the CUDA EP is now wired.

| condition | games | ONNX | score | avg ONNX margin | ONNX ms/move | mainline ms/move |
|---|---:|---:|---:|---:|---:|---:|
| 64 visits | 6 | 6–0–0 | 1.000 | +3.17 | 1792 | 170 |
| 1000 ms/move | 6 | 6–0–0 | 1.000 | +2.00 | 934 | 948 |

Controls: b10 vs b10 through the same harness split 1–1 by colour (no harness
bias), and b10 beat the shipped `b6c96-s305983` 2–0 at 64 visits.  Full game
records, per-game margins and the control JSON are in
[`../conclusions/onnx_match/main_20261201/summary.md`](../conclusions/onnx_match/main_20261201/summary.md)
(git-ignored).

This is a small sample (12 games, correlated openings), and the hardware differed
at the time (mainline CUDA, this route CPU EP).  It is a strength signal, not an
Elo calibration; a proper match needs more games and a fixed independent opening
suite.  The CUDA EP is now wired, so the next match can be CUDA-to-CUDA.

`--backend auto` (the default) appends the CUDA EP and falls back to the CPU EP
if the session cannot be created; `--backend cuda` makes that failure an error;
`--backend cpu` forces the CPU.  The protocol's `set_backend` does the same at
runtime and `capabilities` reports the provider actually in use.

## Known limitations / next steps

* The UI now lists `model/*.onnx` and starts this binary when one is selected; the
  ONNX model has no SHUYINN ruleset byte, so the UI tags it `[ONNX]` instead of
  guessing a ruleset.  The engine still defaults to `nopass`.
* `info.engine` is `mcts_nn`: the shared serializer's `EngineKind` enum has no
  ONNX member.  `capabilities` (`engine=numerith_onnx`) is the authoritative
  name of this route.
* The model has no ruleset input, so the engine cannot verify that it was
  trained for `nopass`.  The default is `nopass`; use `ruleset`/`--ruleset` to
  override.
* `winrate` is the display logistic above, not a model head.
* No symmetry deduplication in the tree (the network is D4-symmetric, so the
  same position under a rotation is currently searched again).
* No batch leaf collection; CUDA EP is wired, DirectML/ROCm are not.  Windows
  DLL loading only.
* `cpuct = 0.25` is a starting point, not a tuned value; `set_cpuct` exists so a
  match can calibrate it without rebuilding.
