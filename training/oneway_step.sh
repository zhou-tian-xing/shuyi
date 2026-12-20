#!/bin/bash
# 单向一代：给一个模型，它自己生成一份新语料，只拿这一份训一次，再和它自己打 400 局。
#
# 规则（反复强调过的那条）：**训练是单向的，同一份数据只训练一次**。所以这里没有
# "replay 上一代 shard"，也没有 current.txt：上一份语料用完之后就不再出现在训练里；
# 下一代由这一代产出的模型重新采。语料只在本代目录下留档，供复查，不再喂模型。
#
# 唯一的例外由 PREV_SHARDS 打开（默认关）：给它一组最近 K 代的 shard，就把它们和本代
# 新语料一起训。这条是 2026-12-09 的臂，用来回答"每代只吃 21 万局面是不是瓶颈"；它是
# 实验开关，不是默认配方——默认仍然是单向。
#
# 用法（服务器上）：
#   GEN=gen_001 MODEL=runs/.../gen_000/models/xxx.bin bash training/oneway_step.sh
#
# GEN 用跟链条一样的 `gen_XXX`（三位数），不要再出现 g001 这种第二种写法。
#
# 产物：
#   $RUN/$GEN/selfplay/shard_000.bin
#   $RUN/$GEN/models/<prefix>-s<steps>-d<data>.bin
#   $RUN/$GEN/arena_vs_parent.log      （400 局 @512，对上一代）
#   runs/eval/v512/<new>__<old>.json   （进排行榜的那份报告）
set -u
cd /root/shuyi_v6 || exit 1

RUN="${RUN:-runs/training/tf2-b12c336nbt2-nopass-20261208}"
GEN="${GEN:?set GEN, e.g. gen_001}"
MODEL="${MODEL:?set MODEL to the parent .bin}"
GAMES="${GAMES:-4000}"
VISITS="${VISITS:-256}"
BATCH_GAMES="${BATCH_GAMES:-64}"
PLAY_GROUPS="${PLAY_GROUPS:-4}"
EPOCHS="${EPOCHS:-24}"
LR="${LR:-1e-4}"
MIN_LR="${MIN_LR:-1e-5}"
ARENA_GAMES="${ARENA_GAMES:-400}"
ARENA_VISITS="${ARENA_VISITS:-512}"
ARENA_BATCH_GAMES="${ARENA_BATCH_GAMES:-64}"
SEARCH_SHAPE="${SEARCH_SHAPE:---root-k 0 --top-k 0 --no-forced-first}"
# Initial values are empirical starting points, exposed for later self-play tuning.
# Dynamic scaling follows the observed utility spread while retaining a bounded
# exploration range. The error-weight floor keeps one prediction from dominating.
UTILITY="${UTILITY:-mixed}"
UTILITY_SCORE="${UTILITY_SCORE:-0.35}"
UTILITY_SCALE="${UTILITY_SCALE:-3.0}"
CPUCT="${CPUCT:-1.5}"
# 探索：temp-moves 是前几手按 temperature 1.0 采样，之后基本贪心。12 手之后
# 自对弈几乎没有随机性，同一批开局会反复走成同几条线；提高到 24 手是给语料
# 加多样性（2026-12-09 用户：没有随机性模型很难增长）。
TEMP_MOVES="${TEMP_MOVES:-12}"
NOISE="${NOISE:-0.25}"
DIRICHLET="${DIRICHLET:-0.3}"
# 自对弈的两档搜索（2026-12-10 起是默认）：25% 的局面做 800 次满算并写进语料，其余
# 只做 100 次快算把棋走下去、不写；胜负已分（连续 5 手 |v-0.5|>0.45）后满算比例降到
# 5%、快算降到 50；另有 2.5% 的概率走一手非常规分支并让下一个局面强制满算。
# 设 TIER_ARGS="" 就回到老行为（每步 --visits、每局面都写）。
TIER_ARGS="${TIER_ARGS:---full-visits 800 --fast-visits 100 --full-prob 0.25 --odd-prob 0.025}"
KOMI="${KOMI:-0.5}"
CHANNELS="${CHANNELS:-336}"
MID="${MID:-168}"
HEADS_NBT="${HEADS_NBT:-8}"
TRUNK="${TRUNK:-nbt2,nbt2,nbt2,tf,nbt2,nbt2,nbt2,tf,nbt2,nbt2,nbt2,tf}"
# 数据：默认只有本代新采的这一份（单向规则）。PREV_SHARDS 给一个空格分隔的清单时，
# 把最近 K 代的语料一起训（"K 代 replay"）——这是 2026-12-09 数据量实验的正题：
# 步数相同的前提下，多喂不同局面能不能比反复看同一份强。
# TARGET_STEPS 设了以后 EPOCHS 由它反推，保证各条臂步数一样，只有数据量在变。
PREV_SHARDS="${PREV_SHARDS:-}"
TARGET_STEPS="${TARGET_STEPS:-}"
train_batch=512
micro_batch=512

DIR="$RUN/$GEN"
LOG="$RUN/oneway.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

if [[ -f "$RUN/$GEN.hold" ]]; then
    log "$GEN waiting for $GEN.hold to be cleared"
    while [[ -f "$RUN/$GEN.hold" ]]; do sleep 10; done
fi

selfplay_args=()
arena_args=()
search_tuning_args=()
if [[ "${DYNAMIC_CPUCT:-1}" == "0" || "${DYNAMIC_CPUCT:-1}" == "false" ]]; then
    search_tuning_args+=(--no-dynamic-cpuct --no-dynamic-cpuct-b)
else
    search_tuning_args+=(--dynamic-cpuct --dynamic-cpuct-b)
fi
search_tuning_args+=(
    --cpuct-prior-std "${DYN_PUCT_PRIOR_STD:-0.15}"
    --cpuct-prior-weight "${DYN_PUCT_PRIOR_WEIGHT:-8}"
    --cpuct-min-scale "${DYN_PUCT_MIN_SCALE:-0.5}"
    --cpuct-max-scale "${DYN_PUCT_MAX_SCALE:-3.0}"
    --uncertainty-reference "${SEARCH_UNCERTAINTY_REFERENCE:-0.15}"
    --uncertainty-floor "${SEARCH_UNCERTAINTY_FLOOR:-0.05}"
    --uncertainty-min-weight "${SEARCH_UNCERTAINTY_MIN_WEIGHT:-0.25}"
    --uncertainty-max-weight "${SEARCH_UNCERTAINTY_MAX_WEIGHT:-3.0}"
)
input_planes=37
wide_args=()
init_args=(--init-model "$MODEL" --freeze-bn)
wide_prefix=
cold_start=0
if [[ -s "$RUN/nested_tf_from" ]]; then
    read -r wide_from < "$RUN/nested_tf_from"
    if [[ "$GEN" =~ ^gen_[0-9]+$ && "$wide_from" =~ ^gen_[0-9]+$ ]] &&
       (( 10#${GEN#gen_} >= 10#${wide_from#gen_} )); then
        wide_args=(--nested-tf)
        wide_prefix=b8c768nbt3tf
        micro_batch="${NESTED_TF_MICRO_BATCH:-128}"
        if (( 10#${GEN#gen_} == 10#${wide_from#gen_} )); then
            init_args=()
            cold_start=1
            LR="${WIDE_COLD_LR:-1e-3}"
            MIN_LR="${WIDE_COLD_MIN_LR:-1e-5}"
        fi
    fi
elif [[ -s "$RUN/wide_arch_from" ]]; then
    read -r wide_from < "$RUN/wide_arch_from"
    if [[ "$GEN" =~ ^gen_[0-9]+$ && "$wide_from" =~ ^gen_[0-9]+$ ]] &&
       (( 10#${GEN#gen_} >= 10#${wide_from#gen_} )); then
        wide_args=(--wide-heads)
        wide_prefix=tf3-b15c512nbt2
        micro_batch="${WIDE_MICRO_BATCH:-128}"
        if (( 10#${GEN#gen_} == 10#${wide_from#gen_} )); then
            # Reuse the b12c336 cold-start schedule on teacher-generated data.
            init_args=()
            cold_start=1
            LR="${WIDE_COLD_LR:-1e-3}"
            MIN_LR="${WIDE_COLD_MIN_LR:-1e-5}"
        fi
    fi
fi
if [[ -s "$RUN/control_planes_from" ]]; then
    read -r first_gen < "$RUN/control_planes_from"
    if [[ "$GEN" =~ ^gen_[0-9]+$ && "$first_gen" =~ ^gen_[0-9]+$ ]] &&
       (( 10#${GEN#gen_} >= 10#${first_gen#gen_} )); then
        input_planes=40
    fi
fi
if [[ -s "$RUN/search_refresh_from" ]]; then
    read -r first_gen < "$RUN/search_refresh_from"
    if [[ "$GEN" =~ ^gen_[0-9]+$ && "$first_gen" =~ ^gen_[0-9]+$ ]] &&
       (( 10#${GEN#gen_} >= 10#${first_gen#gen_} )); then
        selfplay_args=(--refresh-reused-root)
        arena_args=(--no-reuse --noise 0)
    fi
fi
if [[ -n "$wide_prefix" ]]; then input_planes=40; fi
if [[ -s "$RUN/absolute_ownership_from" ]]; then
    read -r first_gen < "$RUN/absolute_ownership_from"
    if [[ "$GEN" =~ ^gen_[0-9]+$ && "$first_gen" =~ ^gen_[0-9]+$ ]] &&
       (( 10#${GEN#gen_} >= 10#${first_gen#gen_} )); then
        input_planes=41
    fi
fi
if [[ -s "$RUN/selfplay_extras_from" ]]; then
    read -r first_gen < "$RUN/selfplay_extras_from"
    if [[ "$GEN" =~ ^gen_[0-9]+$ && "$first_gen" =~ ^gen_[0-9]+$ ]] &&
       (( 10#${GEN#gen_} >= 10#${first_gen#gen_} )); then
        selfplay_args+=(--branch-prob 0.025 --exact-endgame-plies 5 --exact-endgame-nodes 4096)
    fi
fi
if [[ -s "$RUN/rebound_surprise_from" ]]; then
    read -r first_gen < "$RUN/rebound_surprise_from"
    if [[ "$GEN" =~ ^gen_[0-9]+$ && "$first_gen" =~ ^gen_[0-9]+$ ]] &&
       (( 10#${GEN#gen_} >= 10#${first_gen#gen_} )); then
        selfplay_args+=(--rebound-visits "${REBOUND_VISITS:-512}")
    fi
fi

# 同一个目录只跑一次：有了 shard 就不再采，有了模型就不再训。
mkdir -p "$DIR/selfplay" "$DIR/models"

# 等 GPU 空出来（上一场对局可能还在跑）
while pgrep -f '(^|/)shuyi_selfplay_(gpu|search_value|absolute_ownership)( |$)' >/dev/null 2>&1; do
    log "gpu busy, waiting"
    sleep 60
done

if [[ -s "$RUN/search_value_trial_after" ]]; then
    read -r trial_gen < "$RUN/search_value_trial_after"
    if [[ "$trial_gen" =~ ^gen_[0-9]+$ && "$GEN" =~ ^gen_[0-9]+$ ]] &&
       (( 10#${GEN#gen_} == 10#${trial_gen#gen_} + 1 )); then
        while :; do
            gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit 1
            [ -n "$gpu_pids" ] || break
            log "gpu busy, search Value trial waiting"
            sleep 60
        done
        log "$trial_gen search Value trial begins"
        if ! .venv/bin/python training/search_value_trial.py "$RUN" "$trial_gen" >> "$LOG" 2>&1; then
            log "$trial_gen search Value trial failed"
            exit 1
        fi
        rm -- "$RUN/search_value_trial_after" || exit 1
        log "$trial_gen search Value trial done"
    fi
fi

selected_model=$(.venv/bin/python training/select_trial_parent.py "$RUN" "$GEN" "$MODEL") || exit 1
if [[ "$selected_model" != "$MODEL" ]]; then
    MODEL="$selected_model"
    log "$GEN selected trial parent $(basename "$MODEL")"
fi
selfplay_binary=./build/shuyi_selfplay_gpu
if [[ "$(basename "$MODEL")" == *-uncertainty-* ]]; then
    if [[ "$cold_start" == 0 ]]; then
        init_args=(--init-model "$MODEL" --freeze-bn --search-value-weight 0.25 --search-error-weight 0.25)
    else
        init_args=(--search-value-weight 0.25 --search-error-weight 0.25)
    fi
    if [[ -z "$wide_prefix" || "$wide_prefix" == b8c768nbt3tf ]]; then
        wide_prefix=b8c768nbt3tf-uncertainty
    elif [[ "$wide_prefix" == tf3-b15c512nbt2 ]]; then
        wide_prefix=tf3-b15c512nbt2-uncertainty
    fi
    selfplay_binary=./build/shuyi_selfplay_search_value
    selfplay_args+=(--uncertainty-weight)
    arena_args+=(--uncertainty-weight --uncertainty-weight-b)
fi
if [[ "$input_planes" == 41 ]]; then
    selfplay_binary=./build/shuyi_selfplay_gpu
    if [[ -x ./build/shuyi_selfplay_absolute_ownership ]]; then
        selfplay_binary=./build/shuyi_selfplay_absolute_ownership
    fi
fi
arena_args+=("${search_tuning_args[@]}")

source .venv/bin/activate 2>/dev/null || true

# 自对弈产物：正常是一次跑完写的 shard_000.bin。自对弈现在每下完一块（64 局）就落一份
# 完整分片 shard_000.partNNN.bin，所以进程被杀、机器重启时，已经下完的棋还在；这种
# 情况下就拿这些分块训练，而不是把烧掉的显卡时间扔掉（2026-12-10 白烧过 7 小时）。
own_shards() {
    if [ -s "$DIR/selfplay/shard_000.bin" ]; then
        echo "$DIR/selfplay/shard_000.bin"
    else
        ls "$DIR"/selfplay/shard_000.part*.bin 2>/dev/null | sort
    fi
}

selfplay_command=("$selfplay_binary")
if [[ -f "$DIR/selfplay/continue" ]]; then
    selfplay_command=(python -u training/continue_selfplay.py "$selfplay_binary")
fi
if [ -z "$(own_shards)" ] || [[ -f "$DIR/selfplay/continue" && ! -s "$DIR/selfplay/shard_000.bin" ]]; then
    log "$GEN self-play begins, parent $(basename "$MODEL"), cpuct=$CPUCT, tier: ${TIER_ARGS:-none}, ${selfplay_args[*]} ${search_tuning_args[*]}"
    if ! "${selfplay_command[@]}" --mode selfplay --model "$MODEL" \
        --games "$GAMES" --batch-games "$BATCH_GAMES" --groups "$PLAY_GROUPS" --stats \
        --ruleset nopass --opening 1 --komi "$KOMI" --temp-moves "$TEMP_MOVES" --temperature 1.0 \
        --a-values 0.5,1.5,-0.5 --visits "$VISITS" $SEARCH_SHAPE $TIER_ARGS "${selfplay_args[@]}" \
        --noise "$NOISE" --dirichlet "$DIRICHLET" \
        --utility "$UTILITY" --utility-score "$UTILITY_SCORE" --utility-scale "$UTILITY_SCALE" \
        --cpuct "$CPUCT" "${search_tuning_args[@]}" --surprise-weight 0.5 --chunk 1024 --seed "$(date +%s)" \
        --out "$DIR/selfplay/shard_000.bin" > "$DIR/selfplay.log" 2>&1; then
        log "$GEN self-play failed"; exit 1
    fi
fi
own=$(own_shards | tr '\n' ' ')
[ -n "$own" ] || { log "$GEN no self-play data"; exit 1; }
rows=0
for f in $own; do
    rows=$(( rows + ($(stat -Lc %s "$f") - 20) / 3112 ))
done
if [ -s "$DIR/selfplay/shard_000.bin" ]; then
    log "$GEN self-play done: $rows positions"
else
    log "$GEN self-play PARTIAL (interrupted): $rows positions in $(echo $own | wc -w) chunk(s), training on those"
fi

SHARDS="$PREV_SHARDS $own"
total_rows=0
for f in $SHARDS; do
    total_rows=$(( total_rows + ($(stat -Lc %s "$f") - 20) / 3112 ))
done
published_model() {
    find "$DIR/models" -maxdepth 1 -type f -name '*-s*-d*.bin' -print | sort | head -1
}

if [ -n "$TARGET_STEPS" ] && [ -z "$(published_model)" ]; then
    per_epoch=$(( (total_rows * 95 / 100 + 511) / 512 ))
    EPOCHS=$(( (TARGET_STEPS + per_epoch - 1) / per_epoch ))
    [ "$EPOCHS" -lt 1 ] && EPOCHS=1
    log "$GEN data: $total_rows positions over $(echo $SHARDS | wc -w) shard(s) -> ${per_epoch} steps/epoch, $EPOCHS epochs for ~$TARGET_STEPS steps"
fi

parse_s() { basename "$1" | sed -n 's/.*-s\([0-9]*\)-d[0-9]*\.bin/\1/p'; }
parse_d() { basename "$1" | sed -n 's/.*-d\([0-9]*\)\.bin/\1/p'; }
parse_prefix() { basename "$1" | sed 's/-s[0-9]*-d[0-9]*\.bin$//'; }

new_model=$(published_model)
if [ -z "$new_model" ]; then
    summary_args=()
    resume_args=()
    if [[ "$input_planes" == 41 ]]; then
        summary_args=(--summary "$DIR/train_summary.json")
        if [[ -s "$DIR/candidate_last.pt" ]]; then
            resume_args=(--resume "$DIR/candidate_last.pt")
        fi
    fi
    log "$GEN training begins: $total_rows positions, $EPOCHS epochs, lr $LR, planes=$input_planes, model=${wide_prefix:-nbtft}, batch=$train_batch, micro_batch=$micro_batch"
    if ! python training/train_model.py \
        --data $SHARDS "${init_args[@]}" "${wide_args[@]}" "${resume_args[@]}" \
        --arch nbtft --channels "$CHANNELS" --mid "$MID" --heads-nbt "$HEADS_NBT" --trunk "$TRUNK" \
        --input-planes "$input_planes" --ruleset nopass --epochs "$EPOCHS" \
        --batch "$train_batch" --micro-batch "$micro_batch" \
        --lr "$LR" --min-lr "$MIN_LR" --value-weight 1.0 --score-weight 0.5 \
        --ownership-weight 0.1 --val 0.05 --seed "$(date +%s)" --device cuda \
        --a-cond --a-anchor "$KOMI" --a-range 4.0 --a-anchor-fraction 0.7 \
        --a-augment --policy-prune 0.1 --amp \
        --out "$DIR/models/candidate.bin" --checkpoint "$DIR/candidate_last.pt" \
        --log-csv "$DIR/train_metrics.csv" "${summary_args[@]}" > "$DIR/train.log" 2>&1; then
        log "$GEN training failed"; exit 1
    fi
    if [[ "$input_planes" == 41 ]]; then
        counts=$(python -c 'import json, sys; s = json.load(open(sys.argv[1])); print(s["steps"], s["samples"])' \
            "$DIR/train_summary.json") || exit 1
        read -r steps samples <<< "$counts"
    else
        per=$(grep -o 'step [0-9]*/[0-9]*' "$DIR/train.log" | head -1 | sed 's|.*/||')
        samples=$(head -1 "$DIR/train.log" | sed -n 's/.*samples=\([0-9]*\).*/\1/p')
        steps=$((EPOCHS * per))
    fi
    prev_s=$(parse_s "$MODEL"); prev_d=$(parse_d "$MODEL"); prefix=$(parse_prefix "$MODEL")
    if [[ -n "$wide_prefix" ]]; then prefix="$wide_prefix"; fi
    if [[ "$input_planes" == 41 && "$prefix" != *-absolute-ownership ]]; then
        prefix+="-absolute-ownership"
    fi
    [[ "$steps" =~ ^[1-9][0-9]*$ && "$samples" =~ ^[1-9][0-9]*$ && -n "$prev_s" ]] || { log "$GEN cannot derive s/d"; exit 1; }
    new_s=$((10#$prev_s + steps))
    new_d=$((10#$prev_d + samples))
    name=$(printf '%s-s%d-d%d.bin' "$prefix" "$new_s" "$new_d")
    mv -f "$DIR/models/candidate.bin" "$DIR/models/$name"
    new_model="$DIR/models/$name"
    log "$GEN trained: $name (val $(grep -o 'val=[0-9.]*' "$DIR/train.log" | tail -1))"
fi

parent_name=$(basename "$MODEL" .bin)
new_name=$(basename "$new_model" .bin)
report="runs/eval/v${ARENA_VISITS}/${new_name}__${parent_name}.json"
raw_report="$DIR/arena_vs_parent.json"
arena_output=()
if ((${#arena_args[@]})); then
    arena_output=(--name-a "$new_name" --name-b "$parent_name" --json "$raw_report")
fi

if ! grep -qs '^MATCH_RESULT ' "$DIR/arena_vs_parent.log" ||
   { ((${#arena_output[@]})) && [ ! -s "$raw_report" ]; }; then
    if ! "$selfplay_binary" --mode match --model "$new_model" --model-b "$MODEL" \
        --games "$ARENA_GAMES" --batch-games "$ARENA_BATCH_GAMES" --visits "$ARENA_VISITS" \
        --ruleset nopass --komi "$KOMI" --opening 2 --chunk 1024 --seed 7 $SEARCH_SHAPE \
        "${arena_args[@]}" "${arena_output[@]}" \
        > "$DIR/arena_vs_parent.log" 2>&1; then
        log "$GEN arena failed"; exit 1
    fi
fi
score=$(sed -n 's/.*"score_a": \([0-9.]*\).*/\1/p' "$DIR/arena_vs_parent.log" | tail -1)
[ -n "$score" ] || { log "$GEN no score in arena log"; exit 1; }

mkdir -p "$(dirname "$report")"
if grep -q '^MATCH_RESULT ' "$DIR/arena_vs_parent.log"; then
    if ((${#arena_output[@]})); then
        cp -- "$raw_report" "$report.tmp" && mv -f -- "$report.tmp" "$report" || exit 1
    else
        grep '^MATCH_RESULT ' "$DIR/arena_vs_parent.log" | tail -1 \
            | sed -e 's/^MATCH_RESULT //' \
                  -e "s/\"a\": \"A\"/\"a\": \"$new_name\"/" \
                  -e "s/\"b\": \"B\"/\"b\": \"$parent_name\"/" > "$report"
    fi
    .venv/bin/python training/leaderboard_import.py --root runs/eval \
        --into runs/leaderboard/matches_512.csv >> "$LOG" 2>&1 || exit 1
    .venv/bin/python training/leaderboard.py --visits 512 >> "$LOG" 2>&1 || exit 1
fi

gain=$(awk -v s="$score" 'BEGIN {
    if (s <= 0) { printf "-999"; exit }
    if (s >= 1) { printf "999"; exit }
    printf "%.1f", 400 * log(s / (1 - s)) / log(10)
}')
log "$GEN result: $score vs $parent_name = ${gain} Elo"
printf '{"gen": "%s", "model": "%s", "parent": "%s", "score_a": %s, "elo_gain": %s, "rows": %s, "total_rows": %s, "shards": %s, "epochs": %s, "games": %s, "visits": %s, "arena_visits": %s, "time": "%s"}\n' \
    "$GEN" "$new_name" "$parent_name" "$score" "$gain" "$rows" "$total_rows" \
    "$(echo $SHARDS | wc -w)" "$EPOCHS" \
    "$GAMES" "$VISITS" "$ARENA_VISITS" "$(date '+%F %T')" \
    >> "$RUN/generations.jsonl"
log "$GEN done; next parent is $new_model"
