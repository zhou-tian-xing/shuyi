#!/bin/bash
# 2026-12-09 夜里的三个实验，串行跑在一张 3080 上：
#
#   1. 数据量：把 gen_001+gen_002+gen_003 三份语料合起来（636k 局面）训一个，
#      步数控制到和常规一代相同（6 轮 ×1180 步 ≈ 16 轮 ×394 步），与父本打 400 局。
#      回答"21 万局面够不够、几代加起来会不会更强"。
#   2. A 值平衡：最新模型自己对自己，A=0.5 / A=1.0 各 400 局（同一批开局、512 visits），
#      按 docs/RULES.zh-CN.md §4.4 与 FINDINGS §9.3 的口径，看红方得点率与和棋率。
#
# 用法：nohup bash training/night_experiments.sh >> <run>/night.log 2>&1 &
set -u
cd /root/shuyi_v6 || exit 1

R=runs/training/tf2-b12c336nbt2-nopass-20261208
PARENT=$R/gen_003/models/tf2-b12c336nbt2-s1039851-d17697474.bin
ARM=$R/arms/replay3
BAL=$R/arms/a_balance
LOG=$R/night_experiments.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

mkdir -p "$ARM/models" "$BAL"

# 等 GPU 空（可能还在跑 256 vs 512）
while pgrep -f 'shuyi_selfplay_gpu' >/dev/null 2>&1; do
    log "gpu busy, waiting"
    sleep 60
done

source .venv/bin/activate 2>/dev/null || true

# ---------- 1. 三份语料合训 ----------
if ! ls "$ARM/models/"*.bin >/dev/null 2>&1; then
    log "replay3 training begins: gen_001+gen_002+gen_003, 6 epochs, lr 2e-5"
    if ! python training/train_resnet.py \
        --data "$R/gen_001/selfplay/shard_000.bin" \
               "$R/gen_002/selfplay/shard_000.bin" \
               "$R/gen_003/selfplay/shard_000.bin" \
        --init-model "$PARENT" --freeze-bn \
        --arch nbtft --channels 336 --mid 168 --heads-nbt 8 \
        --trunk nbt2,nbt2,nbt2,tf,nbt2,nbt2,nbt2,tf,nbt2,nbt2,nbt2,tf \
        --input-planes 37 --ruleset nopass --epochs 6 --batch 512 \
        --lr 2e-5 --min-lr 2e-6 --value-weight 1.0 --score-weight 0.5 \
        --ownership-weight 0.1 --val 0.05 --seed 20261210 --device cuda \
        --a-cond --a-anchor 0.5 --a-range 4.0 --a-anchor-fraction 0.7 \
        --a-augment --policy-prune 0.1 --amp \
        --out "$ARM/candidate.bin" --checkpoint "$ARM/candidate_last.pt" \
        --log-csv "$ARM/train_metrics.csv" > "$ARM/train.log" 2>&1; then
        log "replay3 training failed"; exit 1
    fi
    per=$(grep -o 'step [0-9]*/[0-9]*' "$ARM/train.log" | head -1 | sed 's|.*/||')
    samples=$(head -1 "$ARM/train.log" | sed -n 's/.*samples=\([0-9]*\).*/\1/p')
    prev_s=$(basename "$PARENT" | sed -n 's/.*-s\([0-9]*\)-d[0-9]*\.bin/\1/p')
    prev_d=$(basename "$PARENT" | sed -n 's/.*-d\([0-9]*\)\.bin/\1/p')
    new_s=$((10#$prev_s + 6 * per))
    new_d=$((10#$prev_d + samples))
    name=$(printf 'tf2-b12c336nbt2-s%d-d%d.bin' "$new_s" "$new_d")
    mv -f "$ARM/candidate.bin" "$ARM/models/$name"
    log "replay3 trained: $name (val $(grep -o 'val=[0-9.]*' "$ARM/train.log" | tail -1))"
fi

new_model=$(ls "$ARM/models/"*.bin | head -1)
new_name=$(basename "$new_model" .bin)
parent_name=$(basename "$PARENT" .bin)

if [ ! -s "$ARM/arena_vs_parent.log" ]; then
    ./build/shuyi_selfplay_gpu --mode match --model "$new_model" --model-b "$PARENT" \
        --games 400 --batch-games 16 --visits 512 \
        --ruleset nopass --komi 0.5 --opening 2 --chunk 1024 --seed 7 \
        --root-k 0 --top-k 0 --no-forced-first > "$ARM/arena_vs_parent.log" 2>&1
    log "replay3 arena rc=$?"
fi
score=$(sed -n 's/.*"score_a": \([0-9.]*\).*/\1/p' "$ARM/arena_vs_parent.log" | tail -1)
if [ -n "$score" ]; then
    grep '^MATCH_RESULT ' "$ARM/arena_vs_parent.log" | tail -1 \
        | sed -e 's/^MATCH_RESULT //' \
              -e "s/\"a\": \"A\"/\"a\": \"$new_name\"/" \
              -e "s/\"b\": \"B\"/\"b\": \"$parent_name\"/" \
        > "runs/eval/v512/${new_name}__${parent_name}.json"
    .venv/bin/python training/leaderboard_import.py --root runs/eval \
        --into runs/leaderboard/matches_512.csv >> "$LOG" 2>&1
    .venv/bin/python training/leaderboard.py --visits 512 >> "$LOG" 2>&1
    log "replay3 result: $score vs $parent_name"
fi

# ---------- 2. A 值平衡（最新模型自己对自己） ----------
for a in 0.5 1.0; do
    out="$BAL/a${a/./}.log"
    [ -s "$out" ] && continue
    log "A-balance at A=$a begins"
    ./build/shuyi_selfplay_gpu --mode match --model "$PARENT" --model-b "$PARENT" \
        --games 400 --batch-games 16 --visits 512 \
        --ruleset nopass --komi "$a" --opening 2 --chunk 1024 --seed 7 \
        --root-k 0 --top-k 0 --no-forced-first > "$out" 2>&1
    log "A-balance at A=$a rc=$? $(grep -a '^MATCH_RESULT' "$out" | tail -1)"
done

log "night experiments finished"
