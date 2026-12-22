# 数弈（Shuyi）

游戏数弈的实现，以及 AlphaZero 类引擎的实现，游戏不是本人设计。

视频介绍：[必然激烈的抽象棋——数弈](https://www.bilibili.com/video/BV1UEsW6yEyi)

对弈网站：[https://numerith.online/](https://numerith.online/)

项目目标是做出尽可能强的数弈引擎。仓库包含**原生 Win32 界面**、**无头 NN-MCTS 引擎**及训练代码；训练侧是 C++/CUDA 自对弈 + PyTorch 训练器。

本项目文档和代码大多为 AI 写作，部分地方表述可能落后于代码或版本。

权重文件不作为源码仓库内容（会让 clone/push 变慢）；获取方式见下文「权重」。

![数弈原生界面：一局人机对局结束后复盘，左侧是整盘的分析，右侧是棋谱，棋盘上用轮廓标出棋谱接下来走的那一手](docs/screenshot_1_3.png)

## Windows用户使用

去
[**Releases**](https://github.com/zhou-tian-xing/shuyi/releases/) 下载**界面包**。

发布页上有**界面包**和四个**引擎包**（CPU / CUDA / ONNX / 传统引擎）——界面和引擎是两个程序，分别下载：

1. 解压界面包。
2. 把 `shuyi-<版本>-engine-cpu.zip`、`shuyi-<版本>-engine-cuda.zip`、
   `shuyi-<版本>-engine-onnx.zip` 或 `shuyi-<版本>-engine-prob.zip` 解压到同一个目录。
3. 双击 `shuyi.exe`。

CPU/CUDA 包里是 `shuyi_engine.exe`，覆盖就是换后端；也可以在 `shuyi-ui.ini` 里用 `engine=` 指到
别处。ONNX 包是另一个程序 `numerith_onnx_engine.exe`，把 `.onnx` 模型放进 `models/` 或 `model/`
后，界面菜单会列出它并自动选择对应的引擎。传统引擎包是 `shuyi_prob_engine.exe`，不读网络，
在「引擎 → 传统引擎」下使用。界面包的 `models/` 里带着一份随包权重，解压完就能直接下（见下文）。

左侧是分析的结果（胜率、目差、选点、走势），右侧是棋谱树：用 ↑/↓ 或滚轮回溯、点节点跳过去、
点走势图上的一点跳到那一步、Delete 删掉一手和它后面的走法。把鼠标停在棋盘的分析标记上，
数字会换成引擎预期的主变。棋谱可以连分析一起保存（Ctrl+S），再打开时数字还在。
想和机器下就 **对局 → 新建人机对局**（Ctrl+N）：选引擎、每步预算、执红还是执黑、机器的对局方式
（**分析模式**：它的搜索数字进棋谱；**genmove**：只要着法）；对局中不显示分析，结束后整盘的数字
一起回来，带分析的棋谱自动存进 `对局/` 文件夹。
想把整盘棋补齐分析就 **分析 → 自动分析**：给一个手数范围和每个点的预算（分析量 visits/点——
算到这个局面根节点一共这么多访问，已经带过来的算在里面，够了就直接下一步；也可以是秒数，或者
「一选分析量」——算到第一推荐拿到这么多访问），它从起始手沿主干一路算到结束手，每一步接着上一步
的搜索树；改变局面的操作（落子、翻棋谱、换引擎或规则、新开一局、调 A值）会停下它，翻棋谱列表、
开菜单、开对话框不影响它。
想看两台引擎互下就 **对局 → 新建 AI 对局**：红黑各选引擎与模型、各给一个每步预算（visits/步，
或 s/步），再选**分析模式**（每步跑一次 `analyze`，面板上的胜率/选点/主变就是这一手的来历）
或 **genmove**（只要着法，不产生分析数据）。整盘棋自动下完，不需要人；两侧各用一个独立的引擎
进程，对局中分析面板、棋盘标记和棋谱色块照常显示，悬停标记也能看 AI 想走的那条线，
结束对局可以提前停下并保存。
其余操作在 帮助 → 使用指南。

如果有其他渠道下载模型，你可以把模型放在目录下，可以自动识别。

> CPU 版引擎不需要任何额外组件。CUDA 版引擎额外需要 CUDA 12 运行时
> （`cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll`，装 CUDA Toolkit 12.x 即可）。

只要引擎（自己写前端、批量跑对局）：下载 `engine-cpu` / `engine-cuda` 包，或按上面的构建
步骤自己编出 `shuyi_engine.exe`；协议见 [`protocol/ENGINE_PROTOCOL.md`](protocol/ENGINE_PROTOCOL.md)。

---

开发者还需要继续阅读如下部分。

## 仓库里有什么

| 目录 | 内容 |
|---|---|
| `core/` | 规则：棋盘、合法性、计分、对称变换。界面与引擎唯一共享的代码 |
| `engine/` | `shuyi_engine`：无头引擎，行协议（`random` / `mcts` / `mcts_nn`） |
| `shuyi_prob/` | 传统引擎 V0 / V4 / V4-E / V5：概率领地估值 + 严格高低阵型协同，独立 alpha-beta 搜索与 `shuyi_prob_engine` 协议前端 |
| `ui/` | `shuyi.exe`：Win32 界面，不含搜索 |
| `protocol/` | 协议 v2 与一致性测试 |
| `numerith_onnx/` | ONNX 分数网络引擎：另一条搜索（目差目标 + PUCT），吃 `.onnx` |
| `shuyi_nnue/` | NNUE 搜索器：模式码本求值 + PVS α-β，另一条 CPU 路线 |
| `tools/` | 自对弈、锦标赛、证明检查、bench 等开发工具 |
| `training/` | Python 训练与评测流水线 |
| `release/` | 打包与发布脚本 |
| `runs/` | 训练与评测输出（不入库）；权重在 `runs/training/`，选型榜单在 `runs/leaderboard/` |
| `conclusions/` | 结论与证据：对局结论、终局分数见证、ONNX 对照报告、同步校验 |
| `fixtures/` | 回归测试夹具（`classic-v2.bin`、`blocking-v4.bin` 两个小模型） |
| `docs/` | 规则、架构、评测方法、运行报告 |

传统引擎的四种模式怎么算、怎么标定，见
[`shuyi_prob/docs/MODES.zh-CN.md`](shuyi_prob/docs/MODES.zh-CN.md)；它和 MCTS 是两条独立
的搜索路线，主 UI 在 引擎 → 传统引擎 下启动它。

各产品目录都能单独构建，例如 `cmake -S engine -B build-engine -DSHUYI_CUDA=ON`。

## 构建

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
ctest --test-dir build --output-on-failure
```

CUDA 引擎加 `-DSHUYI_CUDA=ON`。Windows 上 nvcc 不接受中文路径，所以构建要走一个 ASCII 镜像目录，
并且这个目录放在仓库外面——不要放进 `C:\`：

```bat
mklink /J <ASCII 路径>\src <本仓库路径>
tools\build_cuda.bat
```

`tools\build_cuda.bat` 负责 vcvars、配置和编译，产物在 `<ASCII 路径>\build\shuyi_engine.exe`
（`SHUYI_CUDA_ROOT` 可改这个位置）。仓库里的 `build-cuda` 是指向该构建树的 junction，
所以 `../build-cuda` 那套引擎发现和打包脚本照旧。

Windows 上改动引擎、搜索或 CUDA 自对弈后，**必须至少通过上述 MSVC + nvcc 构建，且 CUDA
引擎目标必须实际编译成功**。仓库里的 `build/` 是 MinGW CPU 快测目录（`SHUYI_CUDA=OFF`），
其测试只能作补充，不能代替 CUDA 验收，也不要把它当作发布或服务器部署产物。验证
`shuyi_selfplay_gpu` 时还要在同一 ASCII 构建树配置 `-DSHUYI_BUILD_TOOLS=ON`，并显式编译该目标。

出安装包（界面包 + 引擎包 + 源码包）：

```bash
python release/build_packages.py --version <version> --tag <tag> \
    --model runs/training/<run>/gen_XXX/models/<name>.bin
```

`--model` 把这份权重放进界面包的 `models/`，引擎包从不带权重。
打包脚本只对发布目录里的副本执行 `strip --strip-all`（等价于链接器的 `-s`）：MinGW 的界面和 CPU 引擎会去掉符号表，`build/` 里的开发产物保留符号。

ONNX 引擎（`numerith_onnx/`）单独构建、单独打包，包内不含模型和 ONNX Runtime：

```bash
cmake -S numerith_onnx -B numerith_onnx/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build numerith_onnx/build -j 8
python release/build_packages.py --version <version> --tag <tag> --no-ui --no-engine-cpu \
    --engine-onnx numerith_onnx/build/numerith_onnx_engine.exe
```

## 规则

红先，双方轮流在空格放下数字 1–9 的棋子，每种数字各三枚。54 枚落完后按"每格十字上红黑最大数字的符号"
逐格计分，加上 A 值：正则红胜、负则黑胜、零则和棋。三套规则共享计分，只在落子限制和终局时机上不同：

| 规则集 | 落子限制 | 无子可落时 |
|---|---|---|
| `classic` | 任意空格 | 不存在（54 手终局） |
| `blocking` | 四邻有异色且数字 ≥ n 则非法 | 强制过手，连续两次终局 |
| `nopass`（默认） | 同上 | 立刻终局计分 |

A 值是可调的平衡参数，不是规则的一部分：界面默认 +0.5（可在界面设置或 `shuyi-ui.ini` 里改）；
训练与评测按规则取默认值（见 `training/evalconfig.py`）；协议未收到 `set_a` 时使用引擎自身默认
（见 `engine/include/shuyi/engine.h`）。A 的等价类与和棋性质见
[`docs/RULES.zh-CN.md`](docs/RULES.zh-CN.md)。

## 权重

权重不进仓库：它只是数据，而且一直在变；源码树里不再保留 `models/` 目录，权重只作为
`runs/training/` 下的训练输出存在，或由发布页/发布包提供。本地选模型看两个地方：

- **权重**：`runs/training/<run>/gen_XXX/models/*.bin`，每个 run 的 `manifest.json` 或
  `generations.jsonl` 记着它的来历；
- **强弱**：[`runs/leaderboard/leaderboard.md`](runs/leaderboard/leaderboard.md) 及
  `runs/leaderboard/matches_<visits>.csv`，先在榜单选名字，再到 `runs/training/` 找同名文件。

**界面包里带一份随包权重**（`shuyi-<版本>-ui.zip` 里的 `models/` 目录），所以下载界面包和
任一引擎包就能直接下棋；引擎包本身从不带权重，换模型只是换界面包 `models/` 里那个文件。
[Releases](https://github.com/zhou-tian-xing/shuyi/releases) 里的版本说明会记着随包的权重。

在开发树里从仓库根目录启动界面时，它会自动扫描 `runs/training/.../models/` 并列出
模型；也可以把任意 `.bin` 放进名为 `models/` 的目录，或用 `SHUYI_MODEL_DIRS` 指定
扫描根。规则集写在模型头里，不在文件名里。文件名按
`tfA-bMcNnbt-sX-dY.bin`（`SHUYINN5` 的 nbt+注意力主干）、
`b8c768nbt3tf-...`（嵌套瓶颈 Transformer 主干）或
`b<blocks>c<channels>-s<steps>-d<data>.bin`（ResNet）命名；具体格式以
[`docs/MODELS.zh-CN.md`](docs/MODELS.zh-CN.md) 为准。

`runs/` 下的权重、对局和榜单都是本地产物，不入库；clone 后需要从发布包获取，或按
[`training/README.md`](training/README.md) 重新生成。

ONNX 路由的 `.onnx` 模型走 `numerith_onnx_engine.exe`：放进 `models/` 或 `model/`
时菜单里标成 `[ONNX]`，选中后界面自动切换引擎。ONNX 文件没有 SHUYINN 头，界面不猜
它的规则集。

## 评测

强弱的权威来源是 [`runs/leaderboard/leaderboard.md`](runs/leaderboard/leaderboard.md) 和各
`matches_<visits>.csv`：榜单由 [`training/leaderboard.py`](training/leaderboard.py) 从可追溯的
对局报告生成，Elo 以 `random = 0` 为锚，按规则、A 值与 visits 分表，不同预算或不同评测配置的
数字不混算。评测方法与已知限制见 [`docs/ELO_METHODOLOGY.zh-CN.md`](docs/ELO_METHODOLOGY.zh-CN.md)，
历次结果与模型演变见 [`docs/reports/`](docs/reports/)。本 README 不复制会过期的排名与数字。
（`runs/leaderboard/` 是对局输出目录，不入库。）

## 训练

```bash
HOURS=8 MODEL=<起始 .bin> RUN_NAME=<名字> bash training/run_session.sh
```

用 `training/run_session.sh` 按时长排程时，每代局数与训练步数由
[`training/budget.py`](training/budget.py) 按实测速率决定；具体 run 也可以在命令里固定
这些值（例如 b8 各代记录为 6000 局 × 256 visits）。自对弈是 C++ 树 + CUDA 批量前向。
细节见 [`training/README.md`](training/README.md)。

## 文档

- [`docs/MAINTAINERS.zh-CN.md`](docs/MAINTAINERS.zh-CN.md)：文件地图
- [`protocol/ENGINE_PROTOCOL.md`](protocol/ENGINE_PROTOCOL.md)：协议 v2
- [`docs/MODELS.zh-CN.md`](docs/MODELS.zh-CN.md)：模型选型入口与网络设计
- [`training/README.md`](training/README.md)：训练手册
- [`docs/README.md`](docs/README.md)：文档索引
- [`docs/reports/`](docs/reports/)：历次运行报告
- [`docs/reports/EVOLUTION.zh-CN.md`](docs/reports/EVOLUTION.zh-CN.md)：历代模型、搜索与结论的
  日期化演进日志

## 实现要点

- 坐标 `x,y = 0..8`，`a1` 在左下；81 位 bitboard 用两个 64 位字；Zobrist 含行棋方。
- 传统引擎 `shuyi_prob`：迭代加深 + α-β/PVS + 置换表，预算按节点数；主线 `shuyi_engine`
  走 MCTS / MCTS-NN，仅终局精确求解使用 α-β 剪枝。
- MCTS：SoA 节点与边、PUCT、根与内部宽度上限；同一局面的树可被后续 `analyze` 复用。
- 终局按求解处理：剩余 10 手内尝试精确求解，按短切片渐进进行；先解当前 AI 一选，
  解出一手就发布，再继续解剩余点里当前 AI 的一选，直到所有点解出；单次分析请求有时间/节点总预算，已证明点不再分配 MCTS 访问或求解节点，所有算力只给未证明点。访问预算用完后求解器仍按自己的节点/时间预算收尾并持续发布。
- 网络：ResNet、`SHUYINN5` 的 nbt+注意力主干（含 nbt2 嵌套瓶颈）和嵌套瓶颈 Transformer
  （`b8c768nbt3tf`，`SHUYINN5` 版本 8；带搜索价值/误差头的 uncertainty 版为版本 9）都能读；
  常见输入是 37/40 平面 + 24 维全局量，2026-12-17 起的
  [绝对拥有版](docs/ABSOLUTE_OWNERSHIP.zh-CN.md)为 41 平面 + 25 维全局量（特征版本 4）；
  CPU 与 CUDA（im2col + cuBLAS，批量前向）
  双后端，`--check` 逐位对拍。
- 界面：未解算的点按**访问量**排序；已解算的点按胜率插入所有点之间（精确点之间按目差排序，赢的精确点默认一选），但所有已证明的棋盘标记无条件显示，不按胜率或访问量隐藏。标记上的胜率就是搜索给出的胜率估计，已解算的用精确值显示目差；目差还没解出时不显示网络采样分，写 `--`。已证明点即使没有展开搜索树，也带求解器给出的后续走法，悬停可预览。

## 已知限制

- 早期没有分数头的模型不发布目差，界面相应位置显示 `--`。
- A 的训练分布集中在锚点附近，|A| 较大的读数是外推。
- CPU 版 MCTS-NN 前向是毫秒级，只适合调试。

## 许可

MIT，见 [LICENSE](LICENSE)。
