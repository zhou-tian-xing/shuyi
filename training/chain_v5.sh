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
# 锁文件就在 $RUN 里，所以先建目录：新 run 第一次启动时目录还不存在，
# `exec 9>"$LOCK"` 会直接报 "No such file or directory"，然后 flock 说 fd 坏了。
mkdir -p "$RUN"
BIN="${BIN:-./build/shuyi_selfplay_gpu}"
PY="${PY:-python}"
GAMES="${GAMES:-4000}"          # 每代自对弈局数
# 256 visits：等时下 4,000 局。实测（3080，v5，带 --noise/--dirichlet/--root-k）：
# 4,000 局用了 75.6 分钟，即 0.88 局/秒、GPU 占用 ~82%。不带噪声的裸测是 1.16 局/秒
# （94-96%），差的那 24% 是每局手数被压短造成的假象，不能拿来估预算。1,024 visits 时
# 占用只有 76%；并发形状（batch-games × groups）在 128×8…64×32 之间只差 2%，别再调它。
VISITS="${VISITS:-256}"
# 搜索形状：默认是历史配方（根 32 / 内 16，每个候选强制先试一次）。设成
# SEARCH_SHAPE="--root-k 0 --top-k 0 --no-forced-first" 就是"宽度由访问数决定"的新搜索。
# 同一模型、同样 256 次访问下，新搜索对旧搜索 400 局 350:50（+338 ELO，颜色对称、
# 对照 199:201）；但那只证明它下得更好，能不能把语料变成更强的模型还没测。留成变量
# 而不是改死，是为了两种形状可以并存、也方便回滚。
SEARCH_SHAPE="${SEARCH_SHAPE:---root-k 32 --top-k 16}"
BATCH_GAMES="${BATCH_GAMES:-64}"
# 不要叫 GROUPS：那是 bash 的只读数组（当前用户的组 id），赋值会被忽略，
# 传进 --groups 的会是 0（root 的组 id），整条链就只剩一个组在跑。
PLAY_GROUPS="${PLAY_GROUPS:-16}"   # 16 与 32 实测相同，16 就够喂满
# 同一个 run 同时只许有一个循环：重复启动会让两个实例抢同一个 shard 路径，把
# 一代的语料写花，而且两边都会以为自己该训练。（实测踩过一次。）
LOCK="$RUN/.chain.lock"
# LOG 在下面才定义，但这条 exit 分支在它前面——`set -u` 下 $LOG 未定义会直接
# 报 "unbound variable" 退出，本来是"另一个链已经在跑"的正常拒绝，却变成一行
# 看不懂的错误（2026-12-04 重排链条时踩到）。这里就地给出兜底。
exec 9>"$LOCK"
if ! flock -n 9; then
    echo "[$(date '+%F %T')] another chain already holds $LOCK, exiting" \
        | tee -a "${LOG:-$RUN/chain.log}"
    exit 0
fi
ARENA_GAMES="${ARENA_GAMES:-400}"
ARENA_VISITS="${ARENA_VISITS:-512}"   # 排行榜只收 512 visits 的对局
ARENA_BATCH_GAMES="${ARENA_BATCH_GAMES:-16}"
# 轮数：32，导出最后一轮（不再用 --export-best）。
#
# 之前是 4 轮，依据只有 gen_008 一条曲线（val 2.9818@1 → 2.9905@8），但 2026-12-04
# 量到的是：同一个父代（gen_010）、同一份语料（gen_010+gen_011 shard）、同一个
# seed，32 轮导出最后一轮对 4 轮导出最后一轮，400 局 512 visits komi 0.5：
#   226-174，score 0.565，+45 Elo（1σ ≈ 18）。
# 同时 val_loss 在 12 轮后就走平/回升（2.1975@12 → 2.1965@32），也就是说
# "按 val 挑最好那一轮"挑不出这个 +45——**loss 不是棋力的判据，对局才是**。
# 所以这里固定轮数、导出最后一轮，由每一代与父代的 arena 去检验这个产物；
# 轮数若再改，要再打一场同样的对局，而不是看 loss 曲线。
EPOCHS="${EPOCHS:-32}"
# 架构：这几项直接进 train_model.py。默认值是 2.84M 的六块 nbtft，
# 换架构时整组一起给（见 conclusions/FINDINGS.md 的尺寸选择）。
CHANNELS="${CHANNELS:-256}"
MID="${MID:-128}"
HEADS_NBT="${HEADS_NBT:-8}"
TRUNK="${TRUNK:-nbt,tf,nbt,nbt,tf,nbt}"
# 自对弈的 cpuct：0.25 是旧评估器下按胜率调出来的，新评估器（gen_024 起）
# 没重测；棋力强不等于语料好训，所以先按搜索的缺省 1.5 生成，等对局数据说话。
CPUCT="${CPUCT:-1.5}"
# 第一轮从零训练：新架构没有父代权重可以热启动，轮数和学习率都得按"从零"
# 给，不能沿用热启动的 32 轮 / 2e-5。SCRATCH=1 只作用在第一个 gen 上。
SCRATCH="${SCRATCH:-0}"
EPOCHS_FIRST="${EPOCHS_FIRST:-96}"
LR_FIRST="${LR_FIRST:-1e-3}"
MIN_LR_FIRST="${MIN_LR_FIRST:-1e-5}"
# 从零那一代额外吃的旧语料（空格分隔的 shard 路径）。第一代自己也会产出一份，
# 加上父代目录里的 shard；这里补的是再往前一代，免得从零只见过两代数据。
FIRST_EXTRA_DATA="${FIRST_EXTRA_DATA:-}"
# 模型名前缀：默认沿用父代的名字（同一架构的世代就是这么连起来的）。换架构
# （参数形状不同、权重不通用）时必须显式给，否则新模型会顶着旧架构的名字。
PREFIX="${PREFIX:-}"
# 目标剪枝：自对弈存的策略目标就是 256/512 visits 的访问数分布，
# 噪声底很厚（大多数根孩子只有一两次访问）。0 = 不剪，保持老口径。
POLICY_PRUNE="${POLICY_PRUNE:-0.1}"

# 自对弈搜索用什么效用：和引擎的 search.utility 是同一个定义（引擎默认 mixed）。
# 生成数据的搜索如果和用数据的搜索排序不同，价值头学到的就是另一套"哪一手更好"。
UTILITY="${UTILITY:-winloss}"
UTILITY_SCORE="${UTILITY_SCORE:-0.35}"
UTILITY_SCALE="${UTILITY_SCALE:-3.0}"
# score 模式下 Q 是目差/scale 的量级，cpuct 必须跟着换；设了就盖过 CPUCT。
UTILITY_CPUCT="${UTILITY_CPUCT:-}"
LR="${LR:-2e-5}"
MIN_LR="${MIN_LR:-2e-6}"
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
        --visits "$VISITS" $SEARCH_SHAPE --noise 0.25 --dirichlet 0.3 \
        --utility "$UTILITY" --utility-score "$UTILITY_SCORE" --utility-scale "$UTILITY_SCALE" \
        --cpuct "${UTILITY_CPUCT:-$CPUCT}" \
        --surprise-weight 0.5 --chunk 1024 --seed "$((20261203 + index))" \
        --out "$dir/selfplay/shard_000.bin" > "$dir/selfplay.log" 2>&1; then
        log "$gen self-play failed, see $dir/selfplay.log"; exit 1
    fi
    if [ ! -s "$dir/selfplay/shard_000.bin" ]; then
        log "$gen produced no shard"; exit 1
    fi
    rows=$(( ($(stat -c %s "$dir/selfplay/shard_000.bin") - 64) / 3112 ))
    log "$gen self-play done: $rows positions"

    # 2. 训练：上一代 + 这一代的语料（replay 两代），热启动并冻结折叠的 BN。
    #    第一代若标了 SCRATCH=1，则没有父代权重可用：从零开始、按从零的轮数
    #    和学习率，并且不冻结 BN（BN 这时是 identity，正是要学的东西）。
    prev_dir=$(dirname "$(dirname "$CURRENT")")
    prev_shard="$prev_dir/selfplay/shard_000.bin"
    data=( "$dir/selfplay/shard_000.bin" )
    if [ -f "$prev_shard" ]; then data=( "$prev_shard" "${data[@]}" ); fi
    scratch=0
    if [ "$SCRATCH" = "1" ] && [ "$made" -eq 0 ] \
        && [ -z "$(ls "$RUN"/gen_*/models/*.bin 2>/dev/null)" ]; then
        scratch=1
    fi
    init_args=( --init-model "$CURRENT" --freeze-bn )
    epochs_this="$EPOCHS"
    lr_this="$LR"
    min_lr_this="$MIN_LR"
    if [ "$scratch" -eq 1 ]; then
        if [ -n "$FIRST_EXTRA_DATA" ]; then
            read -r -a extra <<< "$FIRST_EXTRA_DATA"
            data=( "${extra[@]}" "${data[@]}" )
        fi
        init_args=()
        epochs_this="$EPOCHS_FIRST"
        lr_this="$LR_FIRST"
        min_lr_this="$MIN_LR_FIRST"
        [ -n "$PREFIX" ] || { log "$gen SCRATCH=1 needs PREFIX"; exit 1; }
    fi
    if ! "$PY" training/train_model.py \
        --data "${data[@]}" "${init_args[@]}" \
        --arch nbtft --channels "$CHANNELS" --mid "$MID" --heads-nbt "$HEADS_NBT" --trunk "$TRUNK" \
        --input-planes 37 --ruleset "$RULESET" --epochs "$epochs_this" --batch 512 \
        --lr "$lr_this" --min-lr "$min_lr_this" --value-weight 1.0 --score-weight 0.5 \
        --ownership-weight 0.1 --val 0.05 --seed "$((20261203 + index))" --device cuda \
        --a-cond --a-anchor "$KOMI" --a-range 4.0 --a-anchor-fraction 0.7 \
        --a-augment --policy-prune "${POLICY_PRUNE:-0.1}" --amp \
        --out "$dir/candidate.bin" --checkpoint "$dir/candidate_last.pt" \
        --log-csv "$dir/train_metrics.csv" > "$dir/train.log" 2>&1; then
        log "$gen training failed, see $dir/train.log"; exit 1
    fi

    # 3. 规范命名（累计 s/d）。s/d 是**整条链**的累计值（runs/README.md 第 4 条），
    #    换架构也一样：新网虽然形状不同、不能热启动，但它吃的语料还是这条链产出的，
    #    计数就从父代名字里接着加，绝不因为"从零"而归零。
    per=$(grep -o 'step [0-9]*/[0-9]*' "$dir/train.log" | head -1 | sed 's|.*/||')
    samples=$(head -1 "$dir/train.log" | sed -n 's/.*samples=\([0-9]*\).*/\1/p')
    prev_s=$(parse_s "$CURRENT"); prev_d=$(parse_d "$CURRENT")
    if [ "$scratch" -eq 1 ] && [ -n "$PREFIX" ]; then
        prefix="$PREFIX"
    else
        prefix=$(parse_prefix "$CURRENT")
    fi
    [ -n "$per" ] && [ -n "$samples" ] && [ -n "$prev_s" ] || { log "$gen cannot derive s/d"; exit 1; }
    # 名字里的 s 是补零的（051872），bash 会把带前导零的字面量当八进制，
    # 于是 $((prev_s + ...)) 直接报 "value too great for base" 并把这一代吞掉。
    new_s=$((10#$prev_s + epochs_this * per))
    new_d=$((10#$prev_d + samples))
    name=$(printf '%s-s%d-d%d.bin' "$prefix" "$new_s" "$new_d")
    mv -f "$dir/candidate.bin" "$dir/models/$name"
    log "$gen trained: $name (val $(grep -o 'val=[0-9.]*' "$dir/train.log" | tail -1))"

    # 4. 与上一代对局（512 visits，排行榜口径）
    #    判据也用自对弈那套搜索形状：模型是在新搜索的语料上训出来的，
    #    再用"根 32 / 内 16 / 强制首访"的旧尺子量强弱，量的不是它实际的下法。
    #    形状变了之后，gen_019 及之前的分数属于旧尺子，不能与之后的直接比。
    if ! "$BIN" --mode match --model "$dir/models/$name" --model-b "$CURRENT" \
        --games "$ARENA_GAMES" --batch-games "$ARENA_BATCH_GAMES" --visits "$ARENA_VISITS" \
        --ruleset "$RULESET" --komi "$KOMI" --opening 2 --chunk 1024 --seed 7 $SEARCH_SHAPE \
        > "$dir/arena_vs_parent.log" 2>&1; then
        log "$gen arena failed, see $dir/arena_vs_parent.log"; exit 1
    fi
    score=$(sed -n 's/.*"score_a": \([0-9.]*\).*/\1/p' "$dir/arena_vs_parent.log" | tail -1)
    [ -n "$score" ] || { log "$gen no score in arena log"; exit 1; }

    # 4b. 这一局直接进排行榜：对局报告按 eval/ 的规范落成 JSON，再追加进 512 那张表。
    #     表是历史底稿，--into 只往上加，重复导入同一份文件不会翻倍。
    #     `--mode match` 把两边标成 "A"/"B"，排行榜按模型名连边，所以名字在这里
    #     换掉；不换的话导入器会当成"对手没有模型文件：A、B"整局丢掉。
    #
    #     这张表是**一条链**：每代只和自己上一代下过。所以它的最小二乘解就是逐代增量
    #     的累加，和 `runs/leaderboard/lineage.md` 是同一个数，不需要分开记。
    #     反过来说，任何"跳代"的对局（比如为了让新模型连上锚点而打的 A vs 老祖宗）
    #     都会在链上构成回路，把整段分数拉偏——那种对局不要进这张表。
    mkdir -p runs/eval/v512
    report="runs/eval/v512/$(basename "$dir/models/$name" .bin)__$(basename "$CURRENT" .bin).json"
    if ! write_report "$dir/arena_vs_parent.log" \
            "$(basename "$dir/models/$name" .bin)" "$(basename "$CURRENT" .bin)" "$report"; then
        log "$gen no MATCH_RESULT json in $dir/arena_vs_parent.log, leaderboard skipped"
    elif ! "$PY" training/leaderboard_import.py --root runs/eval \
        --into runs/leaderboard/matches_512.csv >> "$LOG" 2>&1; then
        log "$gen leaderboard import failed (the arena result is still in $report)"
    fi

    # 4c. 每代都跑一遍排行榜求解器，把 leaderboard.md 重新算出来。
    #     整张表是一起拟合的：模型只要能顺着对局连到 random 就有分，不需要自己
    #     和 random 下——那种对局在 3000 Elo 的差距下一局 random 也赢不了，一边倒，
    #     读不出任何信息（求解器本来也会把这些格子只当成"≥"）。
    #     所以这里的求解器同时是体检：它若报"互不相连"，就说明有对局没进表、
    #     有模型没有分，那要在日志里喊出来，不能让缺口烂在表里。
    lb_err="$dir/leaderboard.err"
    if "$PY" training/leaderboard.py --visits "$ARENA_VISITS" >> "$LOG" 2>"$lb_err"; then
        if grep -q '互不相连' "$lb_err"; then
            log "$gen LEADERBOARD SPLIT, some models got no rating: $(tr '\n' ' ' < "$lb_err")"
        fi
    else
        log "$gen leaderboard solver failed, see $lb_err"
    fi

    # 5. 这一代就是下一代（generation 就是这个意思：每一代都由前一代产生）。
    #
    #    这里没有门槛。曾经有过 0.50 / 0.40 的"要不要回上一代"，但被拒之后，下一代
    #    仍然从同一个父代热启动、仍然吃"父代自对弈 + 自己再自对弈"两批由同一个策略
    #    生成的语料——那不是保守，是把这一代换个种子重跑一遍（gen_008 就白跑过一次）。
    #
    #    分数不丢，只是不再当闸门，而是当测量：每代记下相对父代的 Elo 差
    #    （400*log10(s/(1-s))）。这一差长期压在 +25 以下，说明配方到顶了，
    #    该改学习率或者模型大小，而不是继续熬代数。
    parent_name=$(basename "$CURRENT")
    gain=$(awk -v s="$score" 'BEGIN {
        if (s <= 0) { printf "-999"; exit }
        if (s >= 1) { printf "999"; exit }
        printf "%.1f", 400 * log(s / (1 - s)) / log(10)
    }')
    CURRENT="$dir/models/$name"
    echo "$CURRENT" > "$RUN/current.txt"
    printf '{"gen": "%s", "model": "%s", "parent": "%s", "score_a": %s, "elo_gain": %s, "rows": %s, "games": %s, "visits": %s, "arena_visits": %s, "time": "%s"}\n' \
        "$gen" "$name" "$parent_name" \
        "$score" "$gain" "$rows" "$GAMES" "$VISITS" "$ARENA_VISITS" "$(date '+%F %T')" \
        >> "$RUN/generations.jsonl"
    log "$gen result: $score vs $parent_name = ${gain} Elo"
    if awk -v g="$gain" 'BEGIN { exit !(g < 25) }'; then
        log "$gen gain ${gain} Elo is under the +25 bar: this recipe has peaked, change lr or model size before running many more"
    fi

    made=$((made + 1))
    index=$((index + 1))
done

log "chain finished after $made generation(s); current model: $CURRENT"
