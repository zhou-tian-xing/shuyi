#!/usr/bin/env python3
"""Read the current training chain's status over SSH."""

import argparse
import shlex
import sys

import ssh


DEFAULT_RUN = "/root/shuyi/runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220"
STATUS = r"""
set -eu
cd /root/shuyi_v6
date -Iseconds
systemctl show shuyi-training-chain.service -p ActiveState -p SubState -p NRestarts
printf '\nGPU 进程\n'
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
printf '\n最近完成的代\n'
if [ -s "$RUN/generations.jsonl" ]; then tail -3 "$RUN/generations.jsonl"; fi
printf '\n实验分支评测\n'
for trial in "$RUN"/gen_*a; do
    [ -d "$trial" ] || continue
    for report in "$trial"/arena_vs_gen_*.json; do
        [ -s "$report" ] || continue
        printf '%s ' "${trial##*/}"
        cat "$report"
    done
done
printf '\n训练链进度\n'
tail -5 "$RUN/oneway.log"
latest=$(sed -nE 's/.* (gen_[0-9]+) (self-play begins|self-play PARTIAL|self-play done|training begins|trained:|done;|search Value trial (begins|done|failed)).*/\1 \2/p' "$RUN/oneway.log" | tail -1)
current=${latest%% *}
if [[ "$latest" == "$current search Value trial "* ]]; then
    trial="${current}a"
    if [ -s "$RUN/$trial/train.log" ]; then
        printf '\n%s/train.log\n' "$trial"
        grep '^epoch .* train=' "$RUN/$trial/train.log" | tail -1
        tail -2 "$RUN/$trial/train.log" | cut -c1-280
    fi
    if [ -f "$RUN/$trial/arena.log" ]; then
        printf '\n%s/arena.log\n' "$trial"
        if [ -s "$RUN/$trial/arena.log" ]; then
            tail -2 "$RUN/$trial/arena.log" | cut -c1-280
        elif [ "$latest" = "$current search Value trial begins" ]; then
            printf '等待评测输出首批局数。\n'
        fi
    elif [ ! -s "$RUN/$trial/train.log" ] && [ "$latest" = "$current search Value trial begins" ]; then
        printf '\n%s/train.log\n等待训练输出。\n' "$trial"
    fi
elif [ -n "$current" ]; then
    for name in selfplay.log train.log arena_vs_parent.log; do
        path="$RUN/$current/$name"
        if [ -s "$path" ]; then
            printf '\n%s/%s\n' "$current" "$name"
            tail -2 "$path" | cut -c1-280
            if [ "$name" = selfplay.log ]; then grep '^REBOUND ' "$path" | tail -1; fi
        elif [ "$name" = selfplay.log ] && [ "$latest" = "$current self-play begins" ]; then
            printf '\n%s/%s\n' "$current" "$name"
            printf '自对弈已启动，等待首批对局完成后输出局数。\n'
        fi
    done
fi
if [ -s runs/leaderboard/leaderboard.md ]; then
    printf '\n512 visits 榜\n'
    sed -n -e '/^## 512 visits/p' -e '/^| [123] |/p' runs/leaderboard/leaderboard.md
fi
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=DEFAULT_RUN, help="server-side run directory")
    args = parser.parse_args()
    command = f"RUN={shlex.quote(args.run)} bash -c {shlex.quote(STATUS)}"
    return ssh.run(command, attempts=3, timeout=30, pty=False)


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    raise SystemExit(main())
