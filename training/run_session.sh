#!/usr/bin/env bash
# One command for a rented GPU window: measure the box, size the run, then run it
# to the clock.
#
#   HOURS=10 MODEL=runs/training/<run>/models/b6c96-s25920-d258451.bin \
#       bash training/run_session.sh
#
# What it does, in order:
#   1. probes self-play throughput with the real model and visit budget
#      (`SHUYI_FAKE_RATE` skips the probe, for checking the arithmetic),
#   2. turns the window into generations x games x epochs (training/budget.py),
#      so the per-generation data and optimizer steps scale with the model,
#   3. runs training/pipeline.py with `--max-hours`, which stops between
#      generations instead of overrunning the rental,
#   4. leaves the plan and the log in the run directory.
#
# Everything after the probe is unattended: the pipeline only needs the GPU and
# the clock.  Nothing here waits for a human.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOURS="${HOURS:-10}"
MODEL="${MODEL:?set MODEL to the weights to continue from}"
VISITS="${VISITS:-1024}"
BLOCKS="${BLOCKS:-6}"
CHANNELS="${CHANNELS:-96}"
RULESET="${RULESET:-nopass}"
KOMI="${KOMI:-0.5}"
# 2e-5 for a warm start.  Measured on the 3080: from the same parent, on the same
# 79k-position shard, for the same 8 epochs, lr 2e-4 came back 53 Elo *below* the
# parent and lr 2e-5 came back 17 Elo above it.  A fresh chain from random weights
# needs the old 2e-4 and is not what this script does (it requires MODEL).
LR="${LR:-2e-5}"
REPLAY_GENS="${REPLAY_GENS:-2}"
SCORE_WEIGHT="${SCORE_WEIGHT:-0.5}"
# A only changes the value target between two integers, so a continuous draw over
# [-4,4] spends most of the capacity on classes the engine never plays: the
# 2026-11-29 run trained 65% of its samples on seven unused A classes and
# val_value at the operating A rose from 0.166 to 0.195 over 28 epochs.  Three
# representatives plus a dominant anchor keep the operating point sharp.
A_VALUES="${A_VALUES:-$KOMI,1.5,-0.5}"
A_ANCHOR_FRACTION="${A_ANCHOR_FRACTION:-0.7}"
ARENA_GAMES="${ARENA_GAMES:-100}"
# 0 = the arena uses the self-play budget.  Measuring the per-generation
# increment at the ladder's budget (512) instead of the training budget is what
# makes the result appendable to runs/leaderboard/matches_512.csv: a table holds
# one visit count, and mixing a 1024-visit game into it is not allowed.
ARENA_VISITS="${ARENA_VISITS:-0}"
ARENA_REFERENCE="${ARENA_REFERENCE:-$MODEL}"
# The probe must use the batch the run uses: probing at 8 measured 0.25 games/s
# where the run actually does 0.45, which sizes the whole session for a box half
# as fast as the one that is running.
BATCH_GAMES="${BATCH_GAMES:-32}"
# Independent game groups running concurrently, each with its own model instance
# and CUDA stream.  One group leaves the card idle while the CPU descends and
# expands; more groups overlap those halves.  The probe below measures each
# candidate on this box and keeps the fastest.
# (Not `GROUPS`: that is a bash builtin array, so the assignment would be
# ignored and the flag would receive the caller's group ids.)
PLAY_GROUPS="${PLAY_GROUPS:-1 2 3}"
SEED="${SEED:-20261201}"
# Which trunk this window trains.  A v5 chain is named after the external model
# it is modelled on (tf2-b4c128nbt), and its `c` is the bottleneck width, not the
# trunk width: b4 nbt blocks, mid 128, trunk 256.
ARCH="${ARCH:-resnet}"
MID="${MID:-128}"
HEADS_NBT="${HEADS_NBT:-8}"
TRUNK="${TRUNK:-}"
OWNERSHIP_WEIGHT="${OWNERSHIP_WEIGHT:-0}"
if [ "$ARCH" = "nbtft" ]; then
    RUN_NAME="${RUN_NAME:-tf2-b${BLOCKS}c${MID}nbt-${RULESET}-$(date +%Y%m%d)}"
else
    RUN_NAME="${RUN_NAME:-b${BLOCKS}c${CHANNELS}-${RULESET}-$(date +%Y%m%d)}"
fi
PYTHON="${SHUYI_PYTHON:-$REPO/.venv/bin/python}"
[ -x "$PYTHON" ] || PYTHON="${SHUYI_PYTHON:-python3}"
command -v "$PYTHON" >/dev/null || { echo "no python: $PYTHON" >&2; exit 1; }
BIN="${SHUYI_SELFPLAY:-$REPO/build/shuyi_selfplay_gpu}"
TRAIN_RATE="${TRAIN_RATE:-20000}"
DRY="${DRY:-0}"
# Parameters from the model file when it exists (exact), from the shape otherwise:
# 37x9 stem + 6 blocks of two 3x3 convs + heads, which is 1.03 M for 6x96.
PARAMS=$("$PYTHON" - "$MODEL" "$BLOCKS" "$CHANNELS" <<'PY'
import os, sys
model, blocks, channels = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
if os.path.exists(model):
    print(f"{(os.path.getsize(model) - 36) / 4 / 1e6:.2f}")   # 36 B header, FP32
else:
    params = 37 * 9 * channels + blocks * 18 * channels * channels + 2000
    print(f"{params / 1e6:.2f}")
PY
)

START=$(date +%s)
RUN_DIR="$REPO/runs/training/$RUN_NAME"
mkdir -p "$RUN_DIR/logs"

if [ -n "${SHUYI_FAKE_RATE:-}" ]; then
    RATE="$SHUYI_FAKE_RATE"
    PLAY_GROUPS=$(echo "$PLAY_GROUPS" | awk '{print $1}')
    echo "using fake probe rate $RATE games/s, $PLAY_GROUPS group(s)"
else
    # Probe every candidate group count on the real model and the real visit
    # budget, then keep the fastest.  Overlapping the CPU half of a tick with
    # another group's kernels only pays when the card is idle between calls; on a
    # box that is already saturated the extra groups cost nothing but buy
    # nothing either.  Measuring beats assuming, and it takes minutes.
    BEST_RATE=0
    BEST_GROUPS=$(echo "$PLAY_GROUPS" | awk '{print $1}')
    for g in $PLAY_GROUPS; do
        PROBE="$RUN_DIR/logs/probe_g$g.log"
        echo "probing self-play: $((BATCH_GAMES * g)) games, $VISITS visits, $g group(s)..."
        "$BIN" --mode selfplay --model "$MODEL" --games $((BATCH_GAMES * g)) \
            --batch-games "$BATCH_GAMES" --groups "$g" --stats \
            --visits "$VISITS" --ruleset "$RULESET" --komi "$KOMI" \
            --root-k 32 --top-k 16 --noise 0.25 --dirichlet 0.3 \
            --temp-moves 12 --temperature 1.0 --opening 2 --seed "$SEED" \
            --chunk 1024 --out "$RUN_DIR/logs/probe.bin" > "$PROBE" 2>&1
        # tail, not head: the progress lines also print a running games/s, and the
        # final summary is the one that counts.
        r=$(grep -o 'games/s=[0-9.]*' "$PROBE" | tail -1 | cut -d= -f2)
        [ -n "$r" ] || { echo "no games/s in $PROBE" >&2; exit 1; }
        echo "  groups=$g: $r games/s  $(grep -o 'gpu=[0-9]*%' "$PROBE" | head -1)"
        if awk "BEGIN{exit !($r > $BEST_RATE)}"; then
            BEST_RATE="$r"
            BEST_GROUPS="$g"
        fi
    done
    rm -f "$RUN_DIR/logs/probe.bin"
    RATE="$BEST_RATE"
    PLAY_GROUPS="$BEST_GROUPS"
    echo "fastest: $RATE games/s with $PLAY_GROUPS group(s)"
fi

# The games floor stays at 2,000: the 2026-12-01 trial's 53 Elo loss turned out
# to be the learning rate, not the data volume (see training/README.md §6), so
# the 3,900-game floor that was briefly set here had no evidence behind it.
# `min_gens=1` stays: a window that cannot hold four honest generations should
# run one big one instead of four starved ones.
SIZING="--min-games ${MIN_GAMES:-2000} --max-games ${MAX_GAMES:-4000} --max-gens ${MAX_GENS:-16} --min-gens ${MIN_GENS:-1}"
"$PYTHON" "$REPO/training/budget.py" --rate "$RATE" --hours "$HOURS" --params "$PARAMS" \
    --visits "$VISITS" --arena-games "$ARENA_GAMES" --train-rate "$TRAIN_RATE" \
    --replay-gens "$REPLAY_GENS" $SIZING \
    --json > "$RUN_DIR/plan.json"
"$PYTHON" "$REPO/training/budget.py" --rate "$RATE" --hours "$HOURS" --params "$PARAMS" \
    --visits "$VISITS" --arena-games "$ARENA_GAMES" --train-rate "$TRAIN_RATE" \
    --replay-gens "$REPLAY_GENS" $SIZING

# Read the plan from inside the run directory: a run path may contain non-ASCII
# characters, and passing it through `python -c` breaks on Windows code pages.
GENS=$(cd "$RUN_DIR" && "$PYTHON" -c 'import json;print(json.load(open("plan.json"))["generations"])')
GAMES=$(cd "$RUN_DIR" && "$PYTHON" -c 'import json;print(json.load(open("plan.json"))["games_per_generation"])')
EPOCHS=$(cd "$RUN_DIR" && "$PYTHON" -c 'import json;print(json.load(open("plan.json"))["epochs"])')
ELAPSED=$(( $(date +%s) - START ))
RACE_HOURS=$("$PYTHON" -c "print(f'{(($HOURS * 3600) - $ELAPSED) / 3600:.3f}')")

echo "launching $GENS generations x $GAMES games x $EPOCHS epochs, deadline ${RACE_HOURS}h from now"

RESUME=""
if [ -f "$RUN_DIR/manifest.json" ]; then
    RESUME="--resume"
    echo "run directory already has a manifest: resuming it"
fi
EXTRA=""
[ "$DRY" = "1" ] && EXTRA="--dry-run"

# The probe above measured *this* binary's throughput and the plan was sized from
# that number, so the run it sized has to use the same binary.  Without the explicit
# flag the pipeline falls back to its own default path (REPO/build/...), which on the
# rented boxes -- source in src/, build tree beside it -- is a different file.
exec "$PYTHON" "$REPO/training/pipeline.py" \
    --run-name "$RUN_NAME" \
    --arch "$ARCH" --mid "$MID" --heads-nbt "$HEADS_NBT" --ownership-weight "$OWNERSHIP_WEIGHT" \
    ${TRUNK:+--trunk "$TRUNK"} \
    --blocks "$BLOCKS" --channels "$CHANNELS" \
    --generations "$GENS" \
    --games-per-gen "$GAMES" \
    --visits "$VISITS" \
    --batch-games "$BATCH_GAMES" \
    --groups "$PLAY_GROUPS" \
    --komi "$KOMI" --ruleset "$RULESET" \
    --a-cond --a-anchor "$KOMI" --a-anchor-fraction "$A_ANCHOR_FRACTION" --a-values "$A_VALUES" \
    --score-weight "$SCORE_WEIGHT" \
    --replay-gens "$REPLAY_GENS" \
    --lr "$LR" --epochs "$EPOCHS" \
    --arena-games "$ARENA_GAMES" --arena-reference "$ARENA_REFERENCE" \
    --arena-visits "$ARENA_VISITS" \
    --seed "$SEED" \
    --oneply-gens 0 \
    --elo-every 0 \
    --max-hours "$RACE_HOURS" \
    --init-model "$MODEL" \
    --selfplay-gpu "$BIN" \
    $EXTRA $RESUME
