#!/bin/bash
# 启动（或重启）无人值守循环。放在仓库里是为了它和 chain_v5.sh 一起被改、被看见——
# 早先这份脚本只存在于服务器的 /root 下，`kill` 之后没人知道当初用什么参数起的。
#
#   bash training/start_chain.sh
#
# 循环没有"跑完"这回事：一代接一代，直到被 kill 或者设了 GEN_LIMIT/DEADLINE。
set -u
cd /root/shuyi

RUN="${RUN:-runs/training/tf2-b4c128nbt-nopass-20261202}"
LOG=/root/logs/chain_run.log
LOCK="$RUN/.chain.lock"
mkdir -p /root/logs "$RUN"

# 同一个 run 只许一个实例。这里问的是 chain_v5.sh 自己持有的那个锁，而不是
# `pgrep -f chain_v5.sh`——后者会匹配到"在命令行里提到这个文件名"的任何进程，
# 包括我自己的 ssh 调用，于是每次都误报"已经在跑"。
if ! flock -n "$LOCK" true 2>/dev/null; then
    echo "a chain already holds $LOCK; kill it first"
    exit 1
fi

# stdin 必须断开：ssh 的 exec 通道会一直等到所有子进程关掉管道，后台进程继承
# 了 stdin 就会把 "nohup … &" 那句挂在那里（表现为调用方卡住不返回）。
nohup env RUN="$RUN" bash training/chain_v5.sh >>"$LOG" 2>&1 </dev/null &

sleep 6
tail -3 "$RUN/chain.log"
