#!/bin/bash
# 单向链条：把 oneway_step.sh 一代接一代地重复。
#
# 为什么不用 chain_v5.sh：那个脚本的每一代都吃"父代语料 + 本代语料"两批（第 213–219 行），
# 而且用的是旧的多样性参数（temp-moves 12 / noise 0.25）。2026-12-10 量到三代合训在同样
# 步数下掉 23 Elo（FINDINGS §19），所以链条的正题是**每代只吃本代这一份**，由本脚本维持。
# 规则和 oneway_step.sh 完全一致：目录只有 gen_XXX、模型名带累计 s/d、没有 current.txt、
# 晋升不看 loss 只看对局。
#
# 用法（服务器上，注意 nohup，机器比会话活得久）：
#   RUN=runs/training/tf2-b12c336nbt2-nopass-20261208 \
#   MODEL=runs/training/tf2-b12c336nbt2-nopass-20261208/gen_003/models/tf2-b12c336nbt2-s1039851-d17697474.bin \
#   GAMES=2000 VISITS=512 LR=1e-5 \
#     nohup bash training/chain_oneway.sh >> /root/logs/chain_oneway.log 2>&1 &
#
# 停：kill 掉这个脚本就行；正在跑的那一代会留在自己的目录里，下次从它接着接（oneway_step.sh
# 看到 shard 就不再采，看到模型就不再训，看到对局日志就不再打）。
set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1

RUN="${RUN:?set RUN to the run directory}"
MODEL="${MODEL:?set MODEL to the .bin this chain starts from}"
GEN_LIMIT="${GEN_LIMIT:-0}"           # 0 = 不限
DEADLINE="${DEADLINE:-}"              # 可选 "YYYY-MM-DD HH:MM"

# 这些原样传给 oneway_step.sh；这里给默认值只是为了日志能打出来。
export GAMES="${GAMES:-4000}"
export VISITS="${VISITS:-256}"
export EPOCHS="${EPOCHS:-16}"
export LR="${LR:-2e-5}"
export MIN_LR="${MIN_LR:-2e-6}"
export TEMP_MOVES="${TEMP_MOVES:-24}"
export NOISE="${NOISE:-0.35}"
export ARENA_GAMES="${ARENA_GAMES:-400}"
export ARENA_VISITS="${ARENA_VISITS:-512}"
export PREV_SHARDS="${PREV_SHARDS:-}"
export TARGET_STEPS="${TARGET_STEPS:-}"
export DYNAMIC_CPUCT="${DYNAMIC_CPUCT:-1}"

mkdir -p "$RUN"
LOG="$RUN/chain.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# 同一个 run 只许有一个循环：两个实例会抢同一个 gen_XXX 目录。
exec 9>"$RUN/.oneway.lock"
if ! flock -n 9; then
    log "another one-way chain holds $RUN/.oneway.lock, exiting"
    exit 0
fi

[ -f "$MODEL" ] || { log "start model $MODEL does not exist"; exit 1; }

deadline_ts=0
if [ -n "$DEADLINE" ]; then
    deadline_ts=$(date -d "$DEADLINE" +%s) || { log "bad DEADLINE: $DEADLINE"; exit 1; }
fi

next_gen() {
    local last
    last=$(ls -d "$RUN"/gen_[0-9][0-9][0-9] 2>/dev/null | sed 's|.*/gen_||' | sort -n | tail -1)
    if [ -z "$last" ]; then echo gen_000; else printf 'gen_%03d' $((10#$last + 1)); fi
}

log "chain start from $(basename "$MODEL"): games=$GAMES visits=$VISITS epochs=$EPOCHS lr=$LR min_lr=$MIN_LR temp_moves=$TEMP_MOVES noise=$NOISE prev_shards='${PREV_SHARDS}'"
made=0
while :; do
    if [ "$GEN_LIMIT" -gt 0 ] && [ "$made" -ge "$GEN_LIMIT" ]; then
        log "reached GEN_LIMIT=$GEN_LIMIT"; break
    fi
    if [ "$deadline_ts" -gt 0 ] && [ "$(date +%s)" -ge "$deadline_ts" ]; then
        log "deadline reached"; break
    fi

    gen=$(next_gen)
    log "=== $gen begins, parent $(basename "$MODEL")"
    if ! GEN="$gen" MODEL="$MODEL" bash training/oneway_step.sh; then
        log "*** $gen failed; chain stops here so the GPU does not loop on a broken step"
        exit 1
    fi

    new=$(ls "$RUN/$gen"/models/*.bin 2>/dev/null | head -1)
    if [ -z "$new" ]; then
        log "*** $gen produced no model; chain stops"
        exit 1
    fi
    MODEL="$new"
    made=$((made + 1))
    log "=== $gen done, next parent $(basename "$MODEL") (made $made)"
done

log "chain finished after $made generation(s); current model $(basename "$MODEL")"
