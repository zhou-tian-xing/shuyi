#!/usr/bin/env bash
# Recover the next interrupted generation after a host restart, then run the chain.
set -euo pipefail
REPO=/root/shuyi_v6
cd "$REPO"
RUN="${RUN:?set RUN to the training run directory}"
if [[ ! -s "$RUN/generations.jsonl" ]]; then
    export MODEL="${MODEL:?set MODEL to the initial teacher}"
    test -s "$MODEL"
    GEN=gen_000 bash training/oneway_step.sh
fi
latest_completed() {
    .venv/bin/python - "$RUN/generations.jsonl" <<'PY'
import json, sys
from pathlib import Path
records = [json.loads(line) for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if line.strip()]
if not records:
    raise SystemExit("no completed generation in generations.jsonl")
record = records[-1]
print(record["gen"], record["model"])
PY
}
latest=( $(latest_completed) )
completed_gen="${latest[0]}"
completed_model="$RUN/$completed_gen/models/${latest[1]}.bin"
test -s "$completed_model"
number=$((10#${completed_gen#gen_} + 1))
while :; do
    gen=$(printf 'gen_%03d' "$number")
    [ -d "$RUN/$gen" ] || break
    GEN="$gen" MODEL="$completed_model" bash training/oneway_step.sh
    latest=( $(latest_completed) )
    completed_gen="${latest[0]}"
    completed_model="$RUN/$completed_gen/models/${latest[1]}.bin"
    test -s "$completed_model"
    number=$((10#${completed_gen#gen_} + 1))
done
export MODEL="$completed_model"
exec bash training/chain_oneway.sh
