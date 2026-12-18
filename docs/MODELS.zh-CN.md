# 模型：选型与设计

本文回答两件事：**本地去哪里找权重、怎么判断哪个更强**，以及**主线网络的结构**。
其他路线不是这条网络：`shuyi_prob` 见 [../shuyi_prob/README.md](../shuyi_prob/README.md)，
NNUE 见 [../shuyi_nnue/README.md](../shuyi_nnue/README.md)，ONNX 引擎见
[../numerith_onnx/README.md](../numerith_onnx/README.md)。

## 1. 仓库里没有 `models/`

仓库不再保存训练权重，也不再保留顶层的 `models/` 目录；原来放在那里的几个可下棋
权重已经删除（只留一份 v2 夹具做格式回归，见 §3）。发布包（界面包）**运行时**仍带
一个 `models/` 目录，那是分发约定，不是维护者选模型的地方。

本地找模型只认两个位置，按下面的顺序用：

| 目的 | 位置 | 看什么 |
|---|---|---|
| 取权重 | `runs/training/<run>/gen_XXX/models/<name>.bin` | 每一代的最终模型；`<run>/manifest.json` 或 `<run>/generations.jsonl` 记着它的来历 |
| 比强弱 | [`runs/leaderboard/leaderboard.md`](../runs/leaderboard/leaderboard.md) 与 `matches_<visits>.csv` | Elo 排名、95% 区间、原始胜/和/负；每个 visits 一张表 |

`runs/leaderboard/` **不存权重**，它只回答“哪个名字更强”。先在榜单里选名字，再到
`runs/training/` 找同名文件；`runs/leaderboard/lineage.md` 记录各代之间的接续关系。

查看 `runs/training/` 时先挑 run（名字写了主干、规则集和日期），再挑代；不要只看
`s`/`d` 数字大就认为强，跨规则、跨 visits 的数字不可直接比较。规则集写在模型头里，
不在文件名里；选错规则时引擎会拒绝。

界面从仓库根目录启动时会递归扫描 `runs/training/.../models/` 并列出模型；它不扫描
`runs/leaderboard/`（那里没有权重）。也可以把任意 `.bin` 放进一个名为 `models/` 的
目录，或用 `SHUYI_MODEL_DIRS` 指定扫描根；界面按文件内容去重，只保留路径更浅的一份。
ONNX 模型走 `model/` 目录和 `numerith_onnx_engine.exe`，与 SHUYINN 权重无关。

## 2. 模型设计

主线引擎有两种网络主干，权重都由 `training/train_model.py` 训练并导出：

| 文件族 | 主干 | 格式 | 备注 |
|---|---|---|---|
| `b<blocks>c<channels>-s<steps>-d<samples>.bin` | ResNet | `SHUYINN2/3/4` | v2 为 19 平面、22 维全局量；v3 为 37 平面；v4 把 A 加进 24 维全局量 |
| `tfA-bMcNnbt-s<steps>-d<samples>.bin`、`b8c768nbt3tf-...` | NBT/注意力、嵌套瓶颈 Transformer | `SHUYINN5`（版本见 `engine/src/nn_v5.cpp`） | 瓶颈卷积 + 相对位置注意力；`b8c768nbt3tf` 是 8×3 嵌套瓶颈 Transformer 主干 |

输入布局：`SHUYINN5` 常见为 37/40 个 9×9 平面 + 24 维全局量；2026-12-17 起的
[绝对拥有版](ABSOLUTE_OWNERSHIP.zh-CN.md)为 41 平面 + 25 维全局量（特征版本 4），
同时兼容旧的 42 平面广播模型。

两种主干的输出形状一致：

- **策略**：81 格 × 9 个数字 = 729 个 logits；搜索只在合法着法上做掩码/归一化。
- **价值**：当前行棋方胜率；v4 及以后的模型能看见 A。
- **分数**（可选）：当前行棋方视角的终局 raw score，供 `mcts_nn` 的目差项使用。
- **ownership**（v5，可选）：每格三分类（对方控制 / 中立 / 我方控制），发布为
  `p(我方) - p(对方)`；旧模型的 19 类头保留兼容，但不作为 ownership 发布。
- **搜索价值 / 误差**（`SHUYINN5` 版本 9，可选）：在 value 头旁增加 root search value
  与误差预测头，供搜索的不确定性加权和动态 PUCT 使用；没有这两个头的模型按单位权重处理。

输入特征、全局量、动作编码和格式必须训练端与 C++ 推理端同步：
`training/train_model.py`、`training/arch_nbtft.py`、`engine/include/shuyi/nn.h`、
`engine/src/nn.cpp`、`engine/src/nn_v5.cpp`。架构的完整推导和逐层规格在
[reports/ARCH_V5_SPEC.zh-CN.md](reports/ARCH_V5_SPEC.zh-CN.md)、
[reports/WIDE_NBTFT_ARCHITECTURE.zh-CN.md](reports/WIDE_NBTFT_ARCHITECTURE.zh-CN.md)
和 [reports/NETWORK_ARCH_GAP.zh-CN.md](reports/NETWORK_ARCH_GAP.zh-CN.md)；
引擎侧总览见 [ENGINE_ARCHITECTURE.zh-CN.md](ENGINE_ARCHITECTURE.zh-CN.md) §5。

`training/arch_nbtft.py` 与 `training/tests/test_arch_nbtft.py` 钉住本仓库的 NBTFT
形状、层数和初始化；`training/v5_parity.py` 逐值比较 PyTorch 与 C++ 前向。
改网络形状时先改规格/测试，再同时改训练端和引擎读取端，否则引擎会拒收或跑出
“看起来合法但数值错了”的权重。

## 3. 测试夹具

`fixtures/` 里的两个小文件只是回归测试夹具，不是可用的棋力模型：

- `classic-v2.bin`：v2 格式、16×2、A 盲、经典规则，覆盖老格式加载与无分数头路径；
- `blocking-v4.bin`：随机初始化的 v4、阻挡规则，覆盖规则集兼容和阻挡模型在
  NoPass 下仍被使用的回归。

它们不在名为 `models/` 的目录里，界面不会把它们列进模型菜单。
