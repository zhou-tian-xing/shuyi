#!/bin/bash
# 自对弈的吞吐与 GPU 占用：同一模型、同一 visits，只改并发形状。
#
# 为什么要测：1,024 visits 下 `nvidia-smi` 报的占用只有 76%，而 b6c96 在同样
# 设置下是 99%。占用低说明 GPU 在等 CPU 端的树操作，而不是算不过来 —— 换形状
# （每组批大小 batch-games、并行组数 groups）能直接补上，且不影响棋力上限。
#
# 用法（服务器上，GPU 空闲时）：
#   MODEL=runs/.../gen_002/models/tf2-b4c128nbt-s051872-d1481662.bin \
#   VISITS=256 GAMES=200 bash training/bench_selfplay.sh "128 8" "128 16" "64 16"
#
# 输出每个形状一行：耗时、局/秒、折算一代 4,000 局的分钟数、平均 GPU 占用。
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

MODEL="${MODEL:?set MODEL to a .bin}"
GAMES="${GAMES:-200}"
VISITS="${VISITS:-256}"
BIN="${BIN:-./build/shuyi_selfplay_gpu}"
# 额外参数原样透传：真实的自对弈带 --stats/--noise/--dirichlet/--root-k，
# 而这些会改变每棵树能同时凑出的叶子数，也就是 GPU 等 CPU 的时长。
EXTRA="${EXTRA:-}"
[ -f "$MODEL" ] || { echo "no such model: $MODEL"; exit 1; }

for cfg in "$@"; do
    bg="${cfg% *}"
    groups="${cfg#* }"
    util=$(mktemp)
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 1000 > "$util" 2>/dev/null &
    mon=$!
    start=$(date +%s%N)
    "$BIN" --mode selfplay --model "$MODEL" --games "$GAMES" --batch-games "$bg" \
        --groups "$groups" --visits "$VISITS" --ruleset nopass --komi 0.5 --opening 2 \
        --temp-moves 12 --temperature 1.0 --seed 5 --chunk 1024 \
        $EXTRA \
        --out /tmp/bench_selfplay.bin > /tmp/bench_selfplay.log 2>&1
    rc=$?
    end=$(date +%s%N)
    kill "$mon" 2>/dev/null
    if [ "$rc" -ne 0 ]; then
        echo "bg=$bg groups=$groups FAILED (see /tmp/bench_selfplay.log)"
        rm -f "$util"
        continue
    fi
    awk -v bg="$bg" -v g="$groups" -v ns=$((end - start)) -v games="$GAMES" -v f="$util" '
        BEGIN {
            s = 0; n = 0
            while ((getline line < f) > 0) {
                gsub(/[^0-9.]/, "", line)
                if (line != "") { s += line; n++ }
            }
            sec = ns / 1e9
            rate = games / sec
            printf "bg=%s groups=%s seconds=%.1f games_per_s=%.3f per_4000_games=%.0fmin mean_util=%.1f%%\n",
                bg, g, sec, rate, 4000 / rate / 60, (n ? s / n : 0)
        }' "$util"
    rm -f "$util"
done
