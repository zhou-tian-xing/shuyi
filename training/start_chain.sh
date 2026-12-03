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
mkdir -p /root/logs

# 同一个 run 只许一个实例：chain_v5.sh 自己有 flock，这里再挡一次是为了不在
# 汇报里看见两个"chain started"。
if pgrep -f '[c]hain_v5\.sh' >/dev/null; then
    echo "a chain is already running; kill it first"
    pgrep -af '[c]hain_v5\.sh'
    exit 1
fi

# stdin 必须断开：ssh 的 exec 通道会一直等到所有子进程关掉管道，后台进程继承
# 了 stdin 就会把 "nohup … &" 那句挂在那里（表现为调用方卡住不返回）。
nohup env RUN="$RUN" bash training/chain_v5.sh >>"$LOG" 2>&1 </dev/null &

sleep 6
echo "chains=$(pgrep -cf '[c]hain_v5\.sh')"
tail -3 "$RUN/chain.log"
