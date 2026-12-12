#!/bin/bash
# 同样时间里，"更多搜索"和"更多对局"哪个更值？
#
# 用户的问题（2026-12-09 23:0x）：不是"512 visits 更强吗"——那当然更强（+137 Elo，
# FINDINGS §18）——而是**同样时间内，把对局数减半、visits 加倍，能不能换来更多 Elo**。
#
# 所以两条臂从同一个父本出发、花同样的自对弈时间、同样约 6.3k 优化步：
#   V：2000 局 × 512 visits  → 约 10.6 万局面，训 32 轮（≈6.3k 步）
#   M：4000 局 × 256 visits  → 约 21.2 万局面，训 16 轮（≈6.3k 步）
# 各自与父本打 400 局 @512，比 +Elo。
#
# 跑在夜里的实验之后（一张 3080 只能串行）。
set -u
cd /root/shuyi_v6 || exit 1

R=runs/training/tf2-b12c336nbt2-nopass-20261208
PARENT=$R/gen_003/models/tf2-b12c336nbt2-s1039851-d17697474.bin
LOG=$R/visits_vs_data.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
source .venv/bin/activate 2>/dev/null || true

wait_gpu() {
    while pgrep -f 'shuyi_selfplay_gpu\|train_resnet\|night_experiments' >/dev/null 2>&1; do
        sleep 60
    done
}

parse_s() { basename "$1" | sed -n 's/.*-s\([0-9]*\)-d[0-9]*\.bin/\1/p'; }
parse_d() { basename "$1" | sed -n 's/.*-d\([0-9]*\)\.bin/\1/p'; }

# run_arm <名字> <局数> <visits> <轮数>
run_arm() {
    local name=$1 games=$2 visits=$3 epochs=$4
    local dir="$R/arms/$name"
    mkdir -p "$dir/models"
    wait_gpu
    if [ ! -s "$dir/selfplay/shard_000.bin" ]; then
        log "$name self-play begins: $games games x $visits visits"
        mkdir -p "$dir/selfplay"
        ./build/shuyi_selfplay_gpu --mode selfplay --model "$PARENT" \
            --games "$games" --batch-games 64 --groups 4 --stats \
            --ruleset nopass --opening 1 --komi 0.5 --temp-moves 24 --temperature 1.0 \
            --a-values 0.5,1.5,-0.5 --visits "$visits" \
            --root-k 0 --top-k 0 --no-forced-first \
            --noise 0.35 --dirichlet 0.3 \
            --utility mixed --utility-score 0.35 --utility-scale 3.0 --cpuct 1.5 \
            --surprise-weight 0.5 --chunk 1024 --seed "$(date +%s)" \
            --out "$dir/selfplay/shard_000.bin" > "$dir/selfplay.log" 2>&1
        log "$name self-play rc=$? size=$(stat -c %s "$dir/selfplay/shard_000.bin" 2>/dev/null)"
    fi
    if ! ls "$dir/models/"*.bin >/dev/null 2>&1; then
        wait_gpu
        log "$name training begins: $epochs epochs"
        python training/train_resnet.py \
            --data "$dir/selfplay/shard_000.bin" --init-model "$PARENT" --freeze-bn \
            --arch nbtft --channels 336 --mid 168 --heads-nbt 8 \
            --trunk nbt2,nbt2,nbt2,tf,nbt2,nbt2,nbt2,tf,nbt2,nbt2,nbt2,tf \
            --input-planes 37 --ruleset nopass --epochs "$epochs" --batch 512 \
            --lr 2e-5 --min-lr 2e-6 --value-weight 1.0 --score-weight 0.5 \
            --ownership-weight 0.1 --val 0.05 --seed 20261211 --device cuda \
            --a-cond --a-anchor 0.5 --a-range 4.0 --a-anchor-fraction 0.7 \
            --a-augment --policy-prune 0.1 --amp \
            --out "$dir/candidate.bin" --checkpoint "$dir/candidate_last.pt" \
            --log-csv "$dir/train_metrics.csv" > "$dir/train.log" 2>&1
        local code=$?
        log "$name training rc=$code $(tail -1 "$dir/train_metrics.csv" 2>/dev/null)"
        [ $code -ne 0 ] && return 1
        local per samples prev_s prev_d new_s new_d fname
        per=$(grep -o 'step [0-9]*/[0-9]*' "$dir/train.log" | head -1 | sed 's|.*/||')
        samples=$(head -1 "$dir/train.log" | sed -n 's/.*samples=\([0-9]*\).*/\1/p')
        prev_s=$(parse_s "$PARENT"); prev_d=$(parse_d "$PARENT")
        new_s=$((10#$prev_s + epochs * per)); new_d=$((10#$prev_d + samples))
        fname=$(printf 'tf2-b12c336nbt2-s%d-d%d.bin' "$new_s" "$new_d")
        mv -f "$dir/candidate.bin" "$dir/models/$fname"
        log "$name trained: $fname"
    fi
    wait_gpu
    local model fname2 score
    model=$(ls "$dir/models/"*.bin | head -1)
    fname2=$(basename "$model" .bin)
    if [ ! -s "$dir/arena_vs_parent.log" ]; then
        ./build/shuyi_selfplay_gpu --mode match --model "$model" --model-b "$PARENT" \
            --games 400 --batch-games 16 --visits 512 \
            --ruleset nopass --komi 0.5 --opening 2 --chunk 1024 --seed 7 \
            --root-k 0 --top-k 0 --no-forced-first > "$dir/arena_vs_parent.log" 2>&1
        log "$name arena rc=$?"
    fi
    score=$(sed -n 's/.*"score_a": \([0-9.]*\).*/\1/p' "$dir/arena_vs_parent.log" | tail -1)
    log "$name result: $score vs $(basename "$PARENT" .bin)"
}

run_arm visits512 2000 512 32
run_arm games4000 4000 256 16
log "visits-vs-data finished"
