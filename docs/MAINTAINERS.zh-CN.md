# 维护者文件地图（数弈）

这份文档只回答三个问题：**某个文件在哪、它是干什么的、改它要注意什么。**
改动代码之前先读这里，比顺着目录猜快得多。

---

## 1. 顶层：产品与开发目录

```
数弈/
├── core/            规则库：棋盘、着法合法性、计分、对称。各产品只链接 core 的规则层
├── engine/          shuyi_engine.exe：无头引擎（搜索/分析/走棋/bench/自对弈）+ 行协议
├── ui/              shuyi.exe：Win32 界面。只管规则与调用，不含任何搜索
├── protocol/        引擎协议（唯一的契约）+ 一致性测试
├── tools/           开发工具：bench、证明检查、自对弈、锦标赛。不随发布
├── training/        Python 训练流水线。不随发布
├── release/         打包脚本
├── conclusions/     结论与证据：FINDINGS、终局分数见证、ONNX 对照报告、同步校验
├── fixtures/        回归测试夹具（classic-v2.bin、blocking-v4.bin 两个小模型）
├── runs/            训练与评测输出（不入库；权重在 runs/training/，榜单在 runs/leaderboard/）
├── shuyi_nnue/      NNUE：模式码本求值器 + PVS α-β 搜索 + 训练/导出/对拍（独立构建）
├── shuyi_prob/      传统引擎：概率领地估值 + alpha-beta，协议前端 shuyi_prob_engine
├── numerith_onnx/   ONNX 分数网络引擎，独立构建
├── config/          引擎专家配置示例（shuyi.cfg）
├── docs/            规则、架构、评测方法、计划、历次运行报告
├── build/           CPU 构建目录（MinGW）
└── build-cuda/      junction → 仓库外的 CUDA 构建树（MSVC + nvcc）
```

依赖关系是硬的，别混：

| 目录 | 可以依赖 | 绝不可以依赖 |
|---|---|---|
| `core/` | 标准库 | 搜索引擎、网络、Win32、任何 I/O 策略 |
| `engine/` | `core/` | `ui/`、`tools/`、`runs/`、Win32 |
| `ui/` | `core/` | `engine/` 的搜索、网络、CUDA——**只能**通过协议通信 |
| `tools/` | `core/`、`engine/` 的库 | 被产品反向依赖 |
| `shuyi_nnue/` | `core/`（只用 `Ruleset` 枚举） | `engine/` 的搜索、`ui/`；它有自己的棋盘与搜索 |

`ui/` 链接 `core/` 是允许的（界面是规则与状态的权威）；`ui/` 链接 `shuyi_search` 是禁止的，
那等于把引擎塞进界面包。CMake 里没有这个 target 可以链，别加回去。

---

## 2. core/ —— 规则

```
core/include/shuyi/
├── rules.h          Ruleset 枚举（Classic / Blocking / NoPass）、规则名与后缀、过手哨兵
├── position.h       棋盘状态：落子/撤销/合法着法/终局/哈希/对称（kSymmetryCount=8）
├── format.h         显示格式（访问数、胜率、均分、目差）
└── io.h             UTF-8 路径与 argv（仓库路径含中文，必须走这里）
core/src/position.cpp  落子/撤销/合法着法/计分/哈希/对称变换
```

改规则时：`position.cpp` 的合法着法与 `Position::play` 必须同时改，测试在
`engine/tests/test_rules.cpp`（含对称性与邻接关系）。计分只有一个实现，别在别处重写。

---

## 3. engine/ —— 搜索与网络

```
engine/include/shuyi/
├── engine.h         Engine 基类、EngineOptions、SearchRequest（visits/reportIntervalMs）、Analysis
├── endgame.h        终盘精确求解：单调界、排序、置换表、渐进式接口
├── mcts.h           （无独立头）MCTS 在 src/mcts.cpp，接口即 Engine
├── nn.h             策略价值网络：SHUYINN2/3/4 格式、特征平面、CPU 前向、NnOutput
├── nn_cuda.h        CUDA 批量前向接口（nn_cuda.cu 实现）
├── nn_v5.h          SHUYINN5 模型读取与 CPU 前向
├── nn_cuda_v5.h     SHUYINN5 的 CUDA 批量前向接口
└── protocol.h       行协议会话（命令解析、位置状态、单搜索线程）
```

```
engine/src/
├── endgame.cpp      终盘 negamax（play/undo），单调界/排序/置换表，渐进切片
├── mcts.cpp         PUCT 树搜索（强制过手、证明回传、对称轨道、访问预算）
├── engine.cpp       三种 Engine 实现（random/mcts/mcts_nn）的适配层
├── nn.cpp           网络加载与前向
├── nn_cuda.cu       CUDA 批量前向
├── nn_v5.cpp        SHUYINN5（NBT/注意力、嵌套瓶颈 Transformer）加载与 CPU 前向
├── nn_cuda_v5.cu    SHUYINN5 的 CUDA 批量前向
├── protocol.cpp     命令集、错误处理、启动握手、bench/selfplay
├── protocol_json.cpp  Analysis → JSON（协议第 4 节的唯一实现）
└── main.cpp         stdin 循环
```

改协议时：`protocol.cpp`（命令）和 `protocol_json.cpp`（字段）必须和
`protocol/ENGINE_PROTOCOL.md` 一起改，然后跑 `protocol/tests/`。

**不要**加回这些（都删除过，原因写在 git 历史里）：
- 树大小上限：撞上限时叶子会被当成终局，产生假的 100% 胜率；
- `SHUYI_UI_BUILTIN_AI`：界面内嵌搜索，等于界面包里带引擎；
- `set_backend` 的静默降级：`cuda` 失败必须 `?`，`auto` 必须在回复里报告实际后端；
- `mcts_nn` 没有模型还能跑：现在 `ready()` 会拒绝。

---

## 4. ui/ —— 界面

```
ui/include/
├── game_record.h    棋谱树：节点、变着、每个局面缓存的分析、保存/加载
├── engine_client.h  子进程 + 管道 + 读线程 + `command()` 同步握手
├── engine_view.h    分析视图结构 + `parseAnalysis()`（JSON → 视图）
├── json.h           极简 JSON 解析器
└── discovery.h      引擎候选路径与 `capabilities` 探测
ui/src/
├── ui_win32.cpp     窗口、菜单、布局、绘制、按键与鼠标
├── game_record.cpp  棋谱树、PGN 式文本（含分析）、与上一手的差值
├── engine_client.cpp 进程/管道/读线程
├── engine_protocol.cpp  解析 info JSON、着法 token
├── json.cpp         JSON 解析
└── discovery.cpp    引擎发现
```

界面里的三条硬规矩：

1. **不计算**。没有引擎就显示错误并提示去“引擎 → 选择引擎程序…”，绝不自己走一步。
2. **不猜**。引擎报错就显示错误；解析不了的分析数据也显示错误，不保留成空白棋盘。
3. **协议版本硬校验**。`proto != 2` 直接拒绝并弹窗说明，不做“可能兼容”的尝试。

启动顺序（`startEngineProcess`）：`boardsize` → `ruleset` → `set_a` → `set_model` →
`set_engine` → `set_backend auto` → `set_visits`，每条都用 `EngineClient::command()`
同步等回复，任何 `?` 都会中止启动并弹窗。

---

## 5. protocol/、tools/、training/

```
protocol/ENGINE_PROTOCOL.md   协议全文（命令表、JSON 字段表、错误与版本规则）
protocol/tests/engine_client.py  Python 客户端（也供训练脚本使用）
protocol/tests/protocol_smoke.py 命令/流式/预算/错误行为的一致性测试
protocol/tests/visit_budget_smoke.py  预算与确定性
tools/research/               证明检查、终局探针、bench、一次性研究
tools/selfplay/               自对弈、锦标赛、对局工具
training/                     训练流水线（pipeline.py 是入口）、评测（arena/elo）、文档
```

`tools/` 与 `training/` 永远不进发布包；`release/build_packages.py` 只拷 `ui/`、`engine/`、
`numerith_onnx/`、`shuyi_prob/`、`protocol/` 的产物（`--model` 才会把一份权重塞进 UI 包，
默认不带；ONNX 引擎包永远不带模型和 ONNX Runtime）。

---

## 6. 构建与打包

```bash
# 开发者：核心 + 引擎 + 界面 + 测试
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 8
cd build && ctest --output-on-failure

# 只有引擎 / 只有界面（两个产品各自独立）
cmake -S engine -B build-engine -DSHUYI_CUDA=ON
cmake -S ui     -B build-ui

# 开发工具（默认不编）
cmake -S .    -B build -DSHUYI_BUILD_TOOLS=ON
cmake -S tools -B build-tools

# 发布包（界面包 + 各引擎包 + 源码包，默认不带权重）；按需选择要打哪些包
python release/build_packages.py --version <version> --tag <tag> \
    --engine-cpu <cpu exe> --engine-cuda <cuda exe> \
    --engine-onnx <onnx exe> --engine-prob <prob exe> --model <权重.bin>
```

`build_packages.py` 只对**拷进发布目录的副本**执行 `strip --strip-all`（等价于链接器的 `-s`）：
发布用的 MinGW `shuyi.exe` / CPU 引擎会去掉 COFF 符号表（几 MB 的符号/字符串表），而 `build/`
里的开发产物保留符号，崩溃转储和调试器还能用。`BUILD.txt` 的 SHA-256 在 strip 之后计算；MSVC
产物没有 COFF 符号表（符号在旁边的 PDB），打包脚本不动它们。

`release/make_alpha.py` 与 `release/build_release.py` 是 1.0 之前那两代打包脚本，已被
`build_packages.py` 取代；留着只是因为历史运行日志里引用了它们的命令行。

CUDA 构建走 `tools\build_cuda.bat`：使用 MSVC + nvcc，nvcc 不接受中文路径，所以源码经一个
ASCII 镜像目录进去，构建树也放在仓库外（默认 `<ASCII 路径>\{src,build}`，
`SHUYI_CUDA_ROOT` 可改）。仓库里的 `build-cuda` 是指向构建树的 junction，不要把它当真目录提交。
引擎、搜索和 CUDA 自对弈改动必须完成这条构建并实际编出 CUDA 引擎；`build/` 的 MinGW
CPU 构建与测试只能补充检查，不能替代。自对弈改动还必须在 `build-cuda` 对应构建树启用
`SHUYI_BUILD_TOOLS=ON` 并编译 `shuyi_selfplay_gpu`。

---

## 7. 改什么去哪里找

| 想改 | 文件 |
|---|---|
| 规则（合法着法、计分、终局） | `core/src/position.cpp`、`engine/tests/test_rules.cpp` |
| 搜索行为（PUCT、预算、证明、对称） | `engine/src/mcts.cpp` |
| 终盘精确求解 | `engine/src/endgame.cpp`、`engine/include/shuyi/endgame.h` |
| 网络格式/特征 | `engine/src/nn.cpp`、`training/train_model.py`（必须同步）；绝对拥有输入见 `docs/ABSOLUTE_OWNERSHIP.zh-CN.md` |
| 模型选型/网络设计 | `docs/MODELS.zh-CN.md`、`training/arch_nbtft.py`、`engine/src/nn_v5.cpp` |
| 协议命令或字段 | `engine/src/protocol.cpp`、`engine/src/protocol_json.cpp`、`protocol/ENGINE_PROTOCOL.md` |
| 界面绘制/交互 | `ui/src/ui_win32.cpp` |
| 棋谱树、棋谱文件、每手颜色 | `ui/src/game_record.cpp`、`ui/tests/test_game_record.cpp`、`docs/RECORD_FORMAT.zh-CN.md` |
| 界面如何解析分析 | `ui/src/engine_protocol.cpp`、`protocol/tests/protocol_smoke.py` |
| 引擎发现/启动 | `ui/src/discovery.cpp`、`startEngineProcess()` |
| 发布包内容 | `release/build_packages.py`、`release/NOTES-*.md` |
