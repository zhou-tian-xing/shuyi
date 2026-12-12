#!/usr/bin/env bash
set -euo pipefail
cd /root/shuyi_v6

run=runs/training/tf2-b12c336nbt2-nopass-20261208
dir=$run/gen_006
program=./build/shuyi_selfplay_gpu
py=.venv/bin/python
parent=tf2-b12c336nbt2-s1042299-d17779657
gen5=tf2-b12c336nbt2-s1051739-d18097645
gen3=tf2-b12c336nbt2-s1039851-d17697474
parent_path=$run/gen_004/models/$parent.bin
gen5_path=$run/gen_005/models/$gen5.bin
report_dir=$dir/leaderboard_reports

exec 9>"$run/.oneway.lock"
flock -n 9
mkdir -p "$dir"/{models,selfplay,eval,leaderboard_reports}

while kill -0 "${1:?pass baseline launcher PID}" 2>/dev/null &&
      [[ $(ps -o stat= -p "$1") != Z* ]]; do
    sleep 10
done

import_results() {
    "$py" training/leaderboard_import.py --root "$report_dir" \
        --into runs/leaderboard/matches_512.csv
    "$py" training/leaderboard.py --visits 512
}

aggregate() {
    "$py" - "$dir" "$report_dir" "$1" "$2" "$3" <<'PY'
import csv
import json
import sys
from pathlib import Path

directory, output = map(Path, sys.argv[1:3])
label, a, b = sys.argv[3:]
paths = [directory / 'eval' / f'{label}_{order}.json' for order in ('forward', 'reverse')]
forward, reverse = [json.loads(path.read_text()) for path in paths]
for report, names in ((forward, (a, b)), (reverse, (b, a))):
    assert (report['a'], report['b']) == names
    assert (report['ruleset'], report['komi'], report['visits'], report['visits_b']) == ('nopass', .5, 512, 512)
    assert report['games'] == report['a_wins'] + report['draws'] + report['b_wins'] == 200
    assert (report['root_k'], report['root_k_b'], report['top_k'], report['top_k_b'], report['seed']) == (32, 32, 16, 16, 7)
pair_rows = []
for path in paths:
    with path.with_suffix('.csv').open(newline='') as file:
        pair_rows.append(list(csv.DictReader(file)))
    assert len(pair_rows[-1]) == 200
for first, second in zip(*pair_rows):
    assert (first['game'], first['a_is_red']) == (second['game'], second['a_is_red'])
    assert first['result'] in ('1', '0', '-1') and second['result'] in ('1', '0', '-1')
scores = [(2 + int(first['result']) - int(second['result'])) / 4
          for first, second in zip(*pair_rows)]
wins = forward['a_wins'] + reverse['b_wins']
draws = forward['draws'] + reverse['draws']
losses = forward['b_wins'] + reverse['a_wins']
score = (wins + draws / 2) / 400
assert sum(scores) / 200 == score
result = dict(forward, games=400, a_wins=wins, draws=draws, b_wins=losses, score_a=score,
              seconds=forward['seconds'] + reverse['seconds'], tree_reuse=False, root_noise=0,
              opening=2, paired_openings=200, opening_pair_scores=scores,
              raw_reports=[str(path) for path in paths])
destination = output / f'{a}__{b}.json'
temporary = destination.with_suffix('.tmp')
temporary.write_text(json.dumps(result, indent=2) + '\n')
temporary.replace(destination)
print(f'{label} {a} vs {b}: {wins}-{draws}-{losses} ({score:.4f})', flush=True)
PY
}

aggregate baseline "$gen5" "$gen3"
import_results

shard=$dir/selfplay/shard_000.bin
if [[ ! -s "$shard" ]]; then
    "$program" --mode selfplay --model "$parent_path" \
        --games 4000 --batch-games 64 --groups 4 --stats \
        --ruleset nopass --opening 1 --komi 0.5 --temp-moves 24 --temperature 1.0 \
        --a-values 0.5,1.5,-0.5 --visits 256 --root-k 32 --top-k 16 --no-forced-first \
        --full-visits 0 --noise 0.35 --dirichlet 0.3 \
        --utility mixed --utility-score 0.35 --utility-scale 3.0 --cpuct 1.5 \
        --surprise-weight 0.5 --chunk 1024 --seed 1796922900 --out "$shard" \
        > "$dir/selfplay.log" 2>&1
fi

summary=$dir/train_summary.json
candidate=$dir/models/candidate.bin
checkpoint=$dir/candidate_last.pt
if [[ ! -s "$summary" ]]; then
    resume=()
    if [[ -s "$checkpoint" ]]; then resume=(--resume "$checkpoint"); fi
    "$py" training/train_resnet.py \
        --data "$shard" --init-model "$parent_path" --freeze-bn \
        --arch nbtft --channels 336 --mid 168 --heads-nbt 8 \
        --trunk nbt2,nbt2,nbt2,tf,nbt2,nbt2,nbt2,tf,nbt2,nbt2,nbt2,tf \
        --input-planes 37 --ruleset nopass --epochs 25 --max-steps 9440 --batch 512 \
        --lr 1e-5 --min-lr 1e-6 --value-weight 1 --score-weight 0.5 --ownership-weight 0.1 \
        --val 0.05 --seed 1796916188 --device cuda --a-cond --a-anchor 0.5 --a-range 4.0 \
        --a-anchor-fraction 0.7 --a-augment --policy-prune 0.1 --amp \
        --out "$candidate" --checkpoint "$checkpoint" --log-csv "$dir/train_metrics.csv" \
        --summary "$summary" "${resume[@]}" >> "$dir/train.log" 2>&1
fi

new=$("$py" - "$summary" <<'PY'
import json
import sys
with open(sys.argv[1]) as file:
    result = json.load(file)
assert result['steps'] == 9440 and result['games'] == 4000
print(f"tf2-b12c336nbt2-s{1042299 + result['steps']}-d{17779657 + result['samples']}")
PY
)
new_path=$dir/models/$new.bin
if [[ -s "$candidate" ]]; then mv "$candidate" "$new_path"; fi
test -s "$new_path"

for order in forward reverse; do
    a=$new; b=$gen5; a_path=$new_path; b_path=$gen5_path
    if [[ "$order" == reverse ]]; then a=$gen5; b=$new; a_path=$gen5_path; b_path=$new_path; fi
    path=$dir/eval/control_$order
    if [[ -s "$path.json" && -s "$path.csv" ]]; then continue; fi
    "$program" --mode match --model "$a_path" --model-b "$b_path" --name-a "$a" --name-b "$b" \
        --games 200 --batch-games 16 --visits 512 --ruleset nopass --komi 0.5 --opening 2 \
        --chunk 1024 --seed 7 --root-k 32 --top-k 16 --no-forced-first --no-reuse --noise 0 \
        --utility mixed --utility-score 0.35 --utility-scale 3.0 --cpuct 1.5 \
        --json "$path.json" --csv "$path.csv" > "$path.log" 2>&1
done
aggregate control "$new" "$gen5"
import_results
date -Iseconds > "$dir/completed.txt"
