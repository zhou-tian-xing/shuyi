# shuyi_nnue — 数弈的 NNUE 搜索器

把"强网络"蒸馏成一个**每节点几微秒**的模式码本评估器，配一个深度优先的 α-β 搜索。
思路来自 Rapfi 的五子棋论文（arXiv:2503.13178）：局部模式 → 码本 → 增量更新 → α-β。
数弈的规则只读半径 1 的**十字**，所以码本比五子棋更小、增量更新更便宜。

* 设计与实测：[`docs/DESIGN.zh-CN.md`](docs/DESIGN.zh-CN.md)
* 诊断与认识：[`docs/DIAGNOSIS.zh-CN.md`](docs/DIAGNOSIS.zh-CN.md)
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
include/shuyi_nnue/   十字码本、棋盘、特征、网络、置换表、搜索、SIMD 运行时分派
src/                  对应实现
tools/                nnue_bench（吞吐）、nnue_move（bestmove/PV/--dump）、nnue_engine
tests/                C++ 测试（规则对拍、增量一致性、minimax 对拍、TT、格式）
python/shuyi_nnue/    编码、规则、Torch 模型、训练与 SHUYINUE 导出
python/tools/         蒸馏数据、训练、对拍、对局与分析工具
python/tests/         Python 侧编码性质与 Python↔C++ 前向对拍
runs/nnue/            本地产物（models / checkpoints / corpora / shards / matches），不入库
```

本地的吞吐、对局成绩和未解决问题属于会随开发变化的快照，不写在这份 README 里；以
`docs/DIAGNOSIS.zh-CN.md` 的日期、`runs/nnue/` 的产物和提交记录为准。

## 引擎（协议 v2）

`build/shuyi_nnue/shuyi_nnue_engine.exe` 说同一份 `protocol/ENGINE_PROTOCOL.md`：
`genmove` / `play` / `analyze` / `report` / `set_model` / `set_visits`（节点数）/ `set_a` 等，
可以被对局与评测工具驱动（它不是主界面默认发现的引擎）。对局工具（两侧不同预算）：

```bat
python shuyi_nnue/python/tools/match_engines.py ^
  --a nnue --a-exe build\shuyi_nnue\shuyi_nnue_engine.exe --a-model m.bin --a-nodes 200000 ^
  --b mcts_nn --b-exe build\shuyi_engine.exe --b-model some.bin --b-visits 512 ^
  --games 20
```

## 与 MCTS-NN 的分工

这不是 MCTS 的替代品，而是另一条算力曲线：MCTS-NN 每节点一次大网络前向（毫秒级，GPU
友好），NNUE α-β 每节点几微秒（CPU 友好）。两条都吃同一份协议，用 `training/arena.py` /
`training/leaderboard.py` 的统一口径比较。
