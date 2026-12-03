#!/bin/bash
# 无人值守的代际循环：自对弈 -> 训练 -> 与上一代对局 -> 按胜负决定是否晋级。
#
# 为什么要有这个脚本：一次代际 = 自对弈 76 分钟 + 训练 8 分钟 + 对局 26 分钟，
# 而人只在两端。中途断掉（本机休眠、SSH 断开）会让链条停在半路，所以整个循环
# 必须在服务器上自己跑完，产物落在 runs/ 的规范布局里（见 runs/README.md）。
#
# 用法（服务器上）：
#   RUN=runs/training/tf2-b4c128nbt-nopass-20261202 \
#   nohup bash training/chain_v5.sh >> /root/logs/chain_run.log 2>&1 &
#
# 默认**一直循环**，除非显式给 DEADLINE 或 GEN_LIMIT。想停就 kill，不要靠
# “到点就不开新代”——机器比会话活得久，等它闲着是白付显卡钱。
#
# 每一代的产物：
#   gen_XXX/selfplay/shard_000.bin     这一代自对弈出的语料
#   gen_XXX/selfplay.log               自对弈的参数与目标统计
#   gen_XXX/train.log                  训练日志
#   gen_XXX/train_metrics.csv          每 epoch 的指标
#   gen_XXX/models/<prefix>-s<steps>-d<data>.bin   规范命名的模型
#   gen_XXX/arena_vs_parent.log        与上一代的对局原始输出
#   runs/eval/v512/<a>__<b>.json       同一局的报告，直接进排行榜
# 当前最优模型的指针：<run>/current.txt；每代一行：<run>/generations.jsonl
set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1

RUN="${RUN:?set RUN to the run directory, e.g. runs/training/tf2-b4c128nbt-nopass-20261203}"
BIN="${BIN:-./build/shuyi_selfplay_gpu}"
PY="${PY:-python}"
GAMES="${GAMES:-4000}"          # 每代自对弈局数
# 256 visits：等时下 4,000 局。实测（3080，v5，带 --noise/--dirichlet/--root-k）：
# 4,000 局用了 75.6 分钟，即 0.88 局/秒、GPU 占用 ~82%。不带噪声的裸测是 1.16 局/秒
# （94-96%），差的那 24% 是每局手数被压短造成的假象，不能拿来估预算。1,024 visits 时
# 占用只有 76%；并发形状（batch-games × groups）在 128×8…64×32 之间只差 2%，别再调它。
VISITS="${VISITS:-256}"
BATCH_GAMES="${BATCH_GAMES:-64}"
# 不要叫 GROUPS：那是 bash 的只读数组（当前用户的组 id），赋值会被忽略，
# 传进 --groups 的会是 0（root 的组 id），整条链就只剩一个组在跑。
PLAY_GROUPS="${PLAY_GROUPS:-16}"   # 16 与 32 实测相同，16 就够喂满
# 同一个 run 同时只许有一个循环：重复启动会让两个实例抢同一个 shard 路径，把
# 一代的语料写花，而且两边都会以为自己该训练。（实测踩过一次。）
LOCK="$RUN/.chain.lock"
exec 9>"$LOCK"
if ! flock -n 9; then
    echo "[$(date '+%F %T')] another chain already holds $LOCK, exiting" | tee -a "$LOG"
    exit 0
fi
ARENA_GAMES="${ARENA_GAMES:-400}"
ARENA_VISITS="${ARENA_VISITS:-512}"   # 排行榜只收 512 visits 的对局
ARENA_BATCH_GAMES="${ARENA_BATCH_GAMES:-16}"
# 重锚：自对弈链只在相邻两代之间下过棋，整条链和 random / 老师那一侧没有任何
# 边，排行榜于是断成两个连通分量——只给含 random 的那组定分，新模型全部没有分
# （gen_002…gen_007 就这么在表外待了一整晚）。每 BRIDGE_EVERY 代额外和
# bootstrap（链条的起点）打一场同口径对局，把图接回去；BRIDGE_NOW=1 让本次进程
# 的第一代立刻打一场。
BRIDGE_EVERY="${BRIDGE_EVERY:-8}"
BRIDGE_NOW="${BRIDGE_NOW:-0}"
BRIDGE_MODEL="${BRIDGE_MODEL:-}"     # 默认取本 run 的 bootstrap/models/*.bin
EPOCHS="${EPOCHS:-8}"
LR="${LR:-2e-5}"
MIN_LR="${MIN_LR:-2e-6}"
PROMOTE="${PROMOTE:-0.50}"       # 候选代至少赢到这个分数才替换当前模型
KOMI="${KOMI:-0.5}"
# 第一手随机：空盘是对称的、搜索在那里也给不出有信息量的分布，与其让模型
# 用还没训过的位置决定开局，不如随机一手，把多样性直接买下来。空盘本身仍不
# 在语料里（外推），但**从第二手起每一手都真的搜过、都进语料**——早先设成 2
# 时漏掉的是 ply 0 和 1 两级，那才是真正的空洞。
OPENING="${OPENING:-1}"
# 每代自对弈按组分配 A（组内共享一个评估器，A 是评估器输入），这样 {-0.5, 0.5, 1.5}
# 三个 A 都是真下出来的对局，而不是把 A=0.5 的对局按终局分数重打标签。
A_VALUES="${A_VALUES:-0.5,1.5,-0.5}"
RULESET="${RULESET:-nopass}"
DEADLINE="${DEADLINE:-}"         # 可选 "YYYY-MM-DD HH:MM"；默认不设，一直循环下去
GEN_LIMIT="${GEN_LIMIT:-0}"      # 0 = 不限
GPU_PATTERN="${GPU_PATTERN:-shuyi_selfplay_gpu}"

mkdir -p "$RUN"
LOG="$RUN/chain.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# 把一场对局的原始输出落成 runs/eval/ 规范的 JSON 报告。
# 取的是 `MATCH_RESULT` 那一行，不是最后一行：引擎在它后面还会打一行
# `seconds=… sims/s=…` 的汇总，早先按 `tail -1` 取，JSON 里存的就是这行汇总，
# 导入器每次解析失败、整代静默跳过（gen_000…gen_002 就是这么丢的）。落盘后再
# `json.load` 验一遍，返回值即"这份报告能不能进表"。
write_report() {   # write_report <对局日志> <a 的名字> <b 的名字> <输出的 json>
    grep '^MATCH_RESULT ' "$1" | tail -1 \
        | sed -e 's/^MATCH_RESULT //' \
              -e "s/\"a\": \"A\"/\"a\": \"$2\"/" \
              -e "s/\"b\": \"B\"/\"b\": \"$3\"/" \
        > "$4"
    "$PY" -c 'import json,sys; json.load(open(sys.argv[1]))' "$4" 2>/dev/null
}

# ---------- 起始模型 ----------
CURRENT="${START_MODEL:-}"
if [ -z "$CURRENT" ] && [ -f "$RUN/current.txt" ]; then
    CURRENT="$(cat "$RUN/current.txt")"
fi
if [ -z "$CURRENT" ]; then
    CURRENT="$(ls -t "$RUN"/gen_*/models/*.bin 2>/dev/null | head -1)"
fi
[ -n "$CURRENT" ] && [ -f "$CURRENT" ] || { log "no start model under $RUN"; exit 1; }
echo "$CURRENT" > "$RUN/current.txt"
log "start from $CURRENT"

deadline_ts=0
if [ -n "$DEADLINE" ]; then
    deadline_ts=$(date -d "$DEADLINE" +%s) || { log "bad DEADLINE: $DEADLINE"; exit 1; }
fi

# 序号从已有的最大 gen_XXX 往后接
next_index() {
    local last
    last=$(ls -d "$RUN"/gen_[0-9][0-9][0-9] 2>/dev/null | sed 's|.*/gen_||' | sort -n | tail -1)
    if [ -z "$last" ]; then echo 0; else echo $((10#$last + 1)); fi
}

# 名字里的累计计数：s<steps>-d<data>
parse_s() { basename "$1" | sed -n 's/.*-s\([0-9]*\)-d[0-9]*\.bin/\1/p'; }
parse_d() { basename "$1" | sed -n 's/.*-d\([0-9]*\)\.bin/\1/p'; }
parse_prefix() { basename "$1" | sed 's/-s[0-9]*-d[0-9]*\.bin$//'; }

# 等 GPU 空出来（上一段可能还在跑对局）
while pgrep -f "$GPU_PATTERN" >/dev/null 2>&1; do
    log "gpu busy, waiting"
    sleep 60
done

source .venv/bin/activate 2>/dev/null || true

index=$(next_index)
made=0
# 重锚的对手：默认取链条的起点 bootstrap（这一串模型就是从它一路长出来的）。
# BRIDGE_NOW=1 时把"本次进程的第一代"也算成一个重锚点，这样重启一次就能立刻
# 把已经掉在表外的那几代接回去，不用等满 BRIDGE_EVERY 代。
if [ -z "$BRIDGE_MODEL" ]; then
    BRIDGE_MODEL=$(ls -t "$RUN"/bootstrap/models/*.bin 2>/dev/null | head -1)
fi
bridge_model="$BRIDGE_MODEL"
bridge_index=0
[ "$BRIDGE_NOW" = "1" ] && bridge_index=$index
[ -n "$bridge_model" ] && [ -f "$bridge_model" ] \
    && log "bridge anchor: $(basename "$bridge_model") every ${BRIDGE_EVERY} gen(s), now=$BRIDGE_NOW" \
    || log "no bridge anchor under $RUN/bootstrap/models, leaderboard may split"
while :; do
    if [ "$GEN_LIMIT" -gt 0 ] && [ "$made" -ge "$GEN_LIMIT" ]; then
        log "reached GEN_LIMIT=$GEN_LIMIT"; break
    fi
    if [ "$deadline_ts" -gt 0 ] && [ "$(date +%s)" -ge "$deadline_ts" ]; then
        log "deadline reached"; break
    fi

    gen=$(printf 'gen_%03d' "$index")
    dir="$RUN/$gen"
    mkdir -p "$dir/selfplay" "$dir/models"
    log "=== $gen begins, parent $(basename "$CURRENT")"

    # 1. 自对弈
    if ! "$BIN" --mode selfplay --model "$CURRENT" \
        --games "$GAMES" --batch-games "$BATCH_GAMES" --groups "$PLAY_GROUPS" --stats \
        --ruleset "$RULESET" --opening "$OPENING" --komi "$KOMI" --temp-moves 12 --temperature 1.0 \
        --a-values "$A_VALUES" \
        --visits "$VISITS" --root-k 32 --top-k 16 --noise 0.25 --dirichlet 0.3 \
        --surprise-weight 0.5 --chunk 1024 --seed "$((20261203 + index))" \
        --out "$dir/selfplay/shard_000.bin" > "$dir/selfplay.log" 2>&1; then
        log "$gen self-play failed, see $dir/selfplay.log"; exit 1
    fi
    if [ ! -s "$dir/selfplay/shard_000.bin" ]; then
        log "$gen produced no shard"; exit 1
    fi
    rows=$(( ($(stat -c %s "$dir/selfplay/shard_000.bin") - 64) / 3112 ))
    log "$gen self-play done: $rows positions"

    # 2. 训练：上一代 + 这一代的语料（replay 两代），热启动并冻结折叠的 BN
    prev_dir=$(dirname "$(dirname "$CURRENT")")
    prev_shard="$prev_dir/selfplay/shard_000.bin"
    data=( "$dir/selfplay/shard_000.bin" )
    if [ -f "$prev_shard" ]; then data=( "$prev_shard" "${data[@]}" ); fi
    if ! "$PY" training/train_resnet.py \
        --data "${data[@]}" --init-model "$CURRENT" --freeze-bn \
        --arch nbtft --channels 256 --mid 128 --heads-nbt 8 --trunk nbt,tf,nbt,nbt,tf,nbt \
        --input-planes 37 --ruleset "$RULESET" --epochs "$EPOCHS" --batch 512 \
        --lr "$LR" --min-lr "$MIN_LR" --value-weight 1.0 --score-weight 0.5 \
        --ownership-weight 0.1 --val 0.05 --seed "$((20261203 + index))" --device cuda \
        --a-cond --a-anchor "$KOMI" --a-range 4.0 --a-anchor-fraction 0.7 \
        --a-values "$KOMI,1.5,-0.5" --amp \
        --out "$dir/candidate.bin" --checkpoint "$dir/candidate_last.pt" \
        --log-csv "$dir/train_metrics.csv" > "$dir/train.log" 2>&1; then
        log "$gen training failed, see $dir/train.log"; exit 1
    fi

    # 3. 规范命名（累计 s/d）
    per=$(grep -o 'step [0-9]*/[0-9]*' "$dir/train.log" | head -1 | sed 's|.*/||')
    samples=$(head -1 "$dir/train.log" | sed -n 's/.*samples=\([0-9]*\).*/\1/p')
    prev_s=$(parse_s "$CURRENT"); prev_d=$(parse_d "$CURRENT"); prefix=$(parse_prefix "$CURRENT")
    [ -n "$per" ] && [ -n "$samples" ] && [ -n "$prev_s" ] || { log "$gen cannot derive s/d"; exit 1; }
    # 名字里的 s 是补零的（051872），bash 会把带前导零的字面量当八进制，
    # 于是 $((prev_s + ...)) 直接报 "value too great for base" 并把这一代吞掉。
    new_s=$((10#$prev_s + EPOCHS * per))
    new_d=$((10#$prev_d + samples))
    name=$(printf '%s-s%d-d%d.bin' "$prefix" "$new_s" "$new_d")
    mv -f "$dir/candidate.bin" "$dir/models/$name"
    log "$gen trained: $name (val $(grep -o 'val=[0-9.]*' "$dir/train.log" | tail -1))"

    # 4. 与上一代对局（512 visits，排行榜口径）
    if ! "$BIN" --mode match --model "$dir/models/$name" --model-b "$CURRENT" \
        --games "$ARENA_GAMES" --batch-games "$ARENA_BATCH_GAMES" --visits "$ARENA_VISITS" \
        --ruleset "$RULESET" --komi "$KOMI" --opening 2 --chunk 1024 --seed 7 \
        > "$dir/arena_vs_parent.log" 2>&1; then
        log "$gen arena failed, see $dir/arena_vs_parent.log"; exit 1
    fi
    score=$(sed -n 's/.*"score_a": \([0-9.]*\).*/\1/p' "$dir/arena_vs_parent.log" | tail -1)
    [ -n "$score" ] || { log "$gen no score in arena log"; exit 1; }

    # 4b. 这一局直接进排行榜：对局报告按 eval/ 的规范落成 JSON，再追加进 512 那张表。
    #     表是历史底稿，--into 只往上加，重复导入同一份文件不会翻倍。
    #     `--mode match` 把两边标成 "A"/"B"，排行榜按模型名连边，所以名字在这里
    #     换掉；不换的话导入器会当成"对手没有模型文件：A、B"整局丢掉。
    mkdir -p runs/eval/v512
    report="runs/eval/v512/$(basename "$dir/models/$name" .bin)__$(basename "$CURRENT" .bin).json"
    if ! write_report "$dir/arena_vs_parent.log" \
            "$(basename "$dir/models/$name" .bin)" "$(basename "$CURRENT" .bin)" "$report"; then
        log "$gen no MATCH_RESULT json in $dir/arena_vs_parent.log, leaderboard skipped"
    elif ! "$PY" training/leaderboard_import.py --root runs/eval \
        --into runs/leaderboard/matches_512.csv >> "$LOG" 2>&1; then
        log "$gen leaderboard import failed (the arena result is still in $report)"
    fi

    # 4c. 重锚：和链条起点（bootstrap）打一场同口径对局，把新模型接回 random 那棵图。
    #     只在第 BRIDGE_EVERY 代做一次，或者本次进程的第一代（BRIDGE_NOW=1）。
    if [ -f "$bridge_model" ] && [ "$BRIDGE_EVERY" -gt 0 ] 2>/dev/null \
            && [ "$index" -gt 0 ] \
            && { [ "$index" -eq "$bridge_index" ] || [ $((index % BRIDGE_EVERY)) -eq 0 ]; }; then
        bridge_report="runs/eval/v512/$(basename "$dir/models/$name" .bin)__$(basename "$bridge_model" .bin).json"
        if [ ! -f "$bridge_report" ]; then
            log "$gen bridging vs $(basename "$bridge_model")"
            if "$BIN" --mode match --model "$dir/models/$name" --model-b "$bridge_model" \
                --games "$ARENA_GAMES" --batch-games "$ARENA_BATCH_GAMES" --visits "$ARENA_VISITS" \
                --ruleset "$RULESET" --komi "$KOMI" --opening 2 --chunk 1024 --seed 7 \
                > "$dir/arena_vs_bridge.log" 2>&1; then
                write_report "$dir/arena_vs_bridge.log" \
                    "$(basename "$dir/models/$name" .bin)" "$(basename "$bridge_model" .bin)" \
                    "$bridge_report" || true
                log "$gen bridge score_a=$(sed -n 's/.*"score_a": \([0-9.]*\).*/\1/p' "$bridge_report")"
            else
                log "$gen bridge match failed, see $dir/arena_vs_bridge.log"
            fi
        fi
        if "$PY" -c 'import json,sys; json.load(open(sys.argv[1]))' "$bridge_report" 2>/dev/null; then
            "$PY" training/leaderboard_import.py --root runs/eval \
                --into runs/leaderboard/matches_512.csv >> "$LOG" 2>&1 \
                || log "$gen bridge import failed (the arena result is still in $bridge_report)"
        else
            log "$gen no bridge report, leaderboard stays split"
        fi
    fi

    # 5. 晋级判定
    parent_name=$(basename "$CURRENT")
    promoted=false
    if awk -v s="$score" -v p="$PROMOTE" 'BEGIN { exit !(s >= p) }'; then
        promoted=true
        CURRENT="$dir/models/$name"
        echo "$CURRENT" > "$RUN/current.txt"
    fi
    printf '{"gen": "%s", "model": "%s", "parent": "%s", "score_a": %s, "promoted": %s, "rows": %s, "games": %s, "visits": %s, "arena_visits": %s, "time": "%s"}\n' \
        "$gen" "$name" "$parent_name" \
        "$score" "$promoted" "$rows" "$GAMES" "$VISITS" "$ARENA_VISITS" "$(date '+%F %T')" \
        >> "$RUN/generations.jsonl"
    log "$gen result: score_a=$score promoted=$promoted"

    made=$((made + 1))
    index=$((index + 1))
done

log "chain finished after $made generation(s); current model: $CURRENT"
