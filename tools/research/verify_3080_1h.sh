#!/usr/bin/env bash
# One hour of verification on the 3080, after the cause of the 2026-12-01
# regression turned out to be the learning rate rather than the data volume.
#
# The open question this has to answer: with the corrected rate, does *one more
# generation* of sequential training actually move the chain up?  The first
# window answered nothing because every generation was trained at 2e-4 and lost
# Elo; a single +17 Elo model (arm a2) is not a chain.
#
#   1. 1,000 games with the +17 model (a2) at the real budget  -> gen-1 data
#   2. preflight on that shard                                -> rate screen
#   3. 8 epochs at 2e-5 from a2                               -> gen-1 weights
#   4. 400 games vs a2, then 400 games vs the original parent  -> Elo
#
# Everything is timed and written to /root/logs/verify.log.
set -euo pipefail
cd /root/shuyi
source .venv/bin/activate

A2=/tmp/a2.bin
PARENT=runs/training/b6c96-nopass-20261129a/models/b6c96-s457407-d4852674.bin
OUT=/root/verify
mkdir -p "$OUT"
SHARD=$OUT/gen1_shard.bin

step() { echo; echo "=== $* (t=+$(date +%s | awk -v s="$START" '{print int(($1-s)/60)}') min)"; }
START=$(date +%s)

step "1/4 self-play: 1,000 games with a2 (lr 2e-5 model, +17 Elo)"
./build/shuyi_selfplay_gpu --mode selfplay \
    --model "$A2" --games 1000 --batch-games 16 --groups 8 --chunk 1024 \
    --visits 1024 --root-k 32 --top-k 16 --noise 0.25 --dirichlet 0.3 \
    --temp-moves 12 --temperature 1.0 --opening 2 \
    --surprise-weight 0.5 --ruleset nopass --komi 0.5 --seed 20261202 \
    --stats --out "$SHARD" 2>&1 | grep -E "wrote|games=|TARGET_STATS|red="

step "2/4 preflight on the fresh shard"
python training/preflight.py --model "$A2" --data "$SHARD" \
    --lrs 2e-5,5e-5 --epochs 8 --out-json "$OUT/preflight.json" 2>&1 | tail -8

step "3/4 train 8 epochs at 2e-5 from a2"
python training/train_model.py --data "$SHARD" --out "$OUT/gen1.bin" \
    --log-csv "$OUT/gen1_metrics.csv" --summary "$OUT/gen1_summary.json" \
    --channels 96 --blocks 6 --input-planes 37 --ruleset nopass \
    --epochs 8 --batch 512 --lr 2e-5 --value-weight 1.0 --score-weight 0.5 \
    --val 0.06 --seed 20261202 --device cuda \
    --a-cond --a-anchor 0.5 --a-range 4.0 --a-anchor-fraction 0.7 \
    --a-values 0.5,1.5,-0.5 --amp --init-model "$A2" 2>&1 \
    | grep -E "^epoch [0-9]+/8 train"

step "4/4 Elo: gen1 vs a2, then gen1 vs the original parent"
./build/shuyi_selfplay_gpu --mode match \
    --model "$OUT/gen1.bin" --model-b "$A2" \
    --games 400 --batch-games 32 --visits 512 \
    --ruleset nopass --komi 0.5 --opening 2 --chunk 1024 --seed 1 2>&1 \
    | grep MATCH_RESULT
./build/shuyi_selfplay_gpu --mode match \
    --model "$OUT/gen1.bin" --model-b "$PARENT" \
    --games 400 --batch-games 32 --visits 512 \
    --ruleset nopass --komi 0.5 --opening 2 --chunk 1024 --seed 1 2>&1 \
    | grep MATCH_RESULT

echo
echo "=== done in $(( ($(date +%s) - START) / 60 )) min"
