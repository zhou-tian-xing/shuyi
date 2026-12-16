# shuyi_nnue — 数弈的 NNUE 搜索器（一期）

把"强网络"蒸馏成一个**每节点几微秒**的模式码本评估器，配一个深度优先的 α-β 搜索。
思路来自 Rapfi 的五子棋论文（arXiv:2503.13178）：局部模式 → 码本 → 增量更新 → α-β。
数弈的规则只读半径 1 的**十字**，所以码本比五子棋更小、增量更新更便宜。

* 设计（为什么是十字、网络结构、搜索形状、实测）：[`docs/DESIGN.zh-CN.md`](docs/DESIGN.zh-CN.md)
* 训练计划与耗时方案：[`docs/PLAN_TRAINING.zh-CN.md`](docs/PLAN_TRAINING.zh-CN.md)

## 快速开始

```bat
cmake -S shuyi_nnue -B build/shuyi_nnue -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/shuyi_nnue -j 8
ctest --test-dir build/shuyi_nnue --output-on-failure

:: 吞吐
build\shuyi_nnue\nnue_bench.exe --random-net --depth 5 --games 6

:: 单局面走子（没有模型也能跑，随机权重只用于看吞吐）
build\shuyi_nnue\nnue_move.exe --model some.bin --moves "e5-5 c4-3" --depth 8 --pv
```

也可以从仓库根一起构建（`-DSHUYI_BUILD_NNUE=ON`，默认开）。

## 目录

```
include/shuyi_nnue/
  pattern.h     十字 → 码本索引（20 状态、四臂排序、177,100 行）
  board.h       搜索用棋盘：增量分数/阻断/直方图、无分配 play/undo、固定着法缓冲
  features.h    每格特征 + 全局/分组累加器（int16 存、int32 累加、精确可逆）
  net.h         SHUYINUE 模型格式与前向（价值头 + cell/number 策略头）
  tt.h          置换表（16B 项、4 项/缓存行、按 depth×age 替换）
  search.h      PVS α-β：单元短名单、LMR/LMP/futility、终局精确区、过手
  simd.h        AVX2/FMA 运行时分派
src/            board / features / net / search / simd
tools/          nnue_bench（吞吐）、nnue_move（bestmove/PV/--dump）
tests/          C++ 测试（规则对拍、增量一致性、minimax 对拍、TT、格式）
python/
  shuyi_nnue/   patterns（编码）、board（规则）、model（torch）、export（读写格式）
  tools/        distill_data（教师标注）、train_distill（训练+导出）
  tests/        test_patterns（编码性质）、test_parity（Python↔C++ 前向对拍）
../runs/nnue/   本地产物（models / checkpoints / corpora / shards / matches），不入库；布局见 ../runs/README.md
```

## 现状（二期，2026-12-13）

* 单线程 **301–313k nodes/s**（depth 5，v2 模型，本机笔记本），目标 150k；
* 21 个 C++ 测试 + 2 个 Python 测试全绿（含关闭剪枝时与 plain minimax 逐值对拍，
  以及 Python↔C++ 的索引/特征/全部 logit 对拍）；
* 端到端可用：主线服务器 shard → 压缩拉取 → 稀疏语料 → 训练 → `SHUYINUE` → C++ 搜索；
* **棋力还不够**：1.57M 局面训练出来的模型对 `mcts_nn` + b4c32 @512 visits **0 胜 5 负**，
  分差 10–20（用一半的每步时间）。根因是策略特征半径，下一步写在
  [`docs/PLAN_TRAINING.zh-CN.md`](docs/PLAN_TRAINING.zh-CN.md) §7.5。

## 引擎（协议 v2）

`build/shuyi_nnue/shuyi_nnue_engine.exe` 说同一份 `protocol/ENGINE_PROTOCOL.md`：
`genmove` / `play` / `analyze` / `report` / `set_model` / `set_visits`（节点数）/ `set_a` 等，
可以直接被界面或 `training/arena.py` 驱动。对局工具（两侧不同预算 + 每步耗时）：

```bat
python shuyi_nnue\python	ools\match_engines.py ^
  --a nnue --a-exe build\shuyi_nnue\shuyi_nnue_engine.exe --a-model m.bin --a-nodes 200000 ^
  --b mcts_nn --b-exe build\shuyi_engine.exe --b-model models4c32-s42012-d595499.bin --b-visits 512 ^
  --games 20
```

## 与 MCTS-NN 的分工

这不是 MCTS 的替代品，而是另一条算力曲线：MCTS-NN 每节点一次大网络前向（毫秒级，GPU
友好），NNUE α-β 每节点几微秒（CPU 友好）。两条都能吃协议，二期会把 NNUE 包成引擎模式，
用同一套 `training/arena.py` / `leaderboard.py` 口径比。
