#!/usr/bin/env python3
"""Read the current training chain's status over SSH."""

import argparse
import shlex
import sys

import ssh


DEFAULT_RUN = "/root/shuyi/runs/training/b8c768nbt3tf-nopass-20261215"
STATUS = r"""
set -eu
cd /root/shuyi_v6
date -Iseconds
systemctl show shuyi-training-chain.service -p ActiveState -p SubState -p NRestarts
printf '\nGPU 进程\n'
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
printf '\n最近完成的代\n'
if [ -s "$RUN/generations.jsonl" ]; then tail -3 "$RUN/generations.jsonl"; fi
printf '\n训练链进度\n'
tail -5 "$RUN/oneway.log"
latest=$(sed -nE 's/.* (gen_[0-9]+) (self-play begins|self-play PARTIAL|self-play done|training begins|trained:|done;).*/\1 \2/p' "$RUN/oneway.log" | tail -1)
current=${latest%% *}
if [ -n "$current" ]; then
    for name in selfplay.log train.log arena_vs_parent.log; do
        path="$RUN/$current/$name"
        if [ -s "$path" ]; then
            printf '\n%s/%s\n' "$current" "$name"
            tail -2 "$path" | cut -c1-280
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
