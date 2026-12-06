# 数弈 1.4

新的引擎后端：一条走 ONNX 分数网络的搜索。界面在 1.3 的基础上接入 ONNX 模型：把
`.onnx` 放进 `model/`，菜单里就会出现，选中后自动启动 `numerith_onnx_engine.exe`。

## 下载哪个

| 你的机器 | 下载 | 里面有什么 |
| --- | --- | --- |
| 任何 x64 Windows | **`shuyi-1.4-ui.zip`** | 界面和文档，不含引擎、不含权重 |
| 任何 x64 Windows | `shuyi-1.4-engine-cpu.zip` | 主线引擎，CPU 版，无需额外组件 |
| 有 NVIDIA GPU | `shuyi-1.4-engine-cuda.zip` | 主线引擎，CUDA 版，需要 CUDA 12 运行时 |
| 想跑 ONNX 模型 | `shuyi-1.4-engine-onnx.zip` | ONNX 引擎，**不含模型、不含 ONNX Runtime** |

解压界面包，再把要用的引擎包解压到同一个目录，双击 `shuyi.exe`。CPU/CUDA 两个包都放
`shuyi_engine.exe`，覆盖就是换后端。ONNX 那条是另一个程序（`numerith_onnx_engine.exe`）；
界面会按模型后缀自动选择它，也可以把 ONNX 模型放进 `model/` 或 `models/`，在
**引擎 → MCTS + 网络** 里选。

## ONNX 引擎

`numerith_onnx` 是独立的一条搜索：它不吃 `.bin`，而是直接跑 `.onnx`，并且**用目差而不是胜率做搜索**。

- **搜索目标是目差**：Q 是预期终局分（`score/10` 为单位），`cpuct = 0.25` 也在同一个单位里；
  排序、选点、终局比较都按目差。胜率只是显示时的 `1/(1+exp(-score/4))`，不是训练出来的头。
- **两种模型契约**，按输入名区分：外部 Numerith FP32 网络（`binary`/`overall` →
  `policy`/`value_score10`），和按 KataGo 架构训练的权重（`binaryInputNCHW`/`globalInputNC` →
  `policy`/`scoremean`/`value_winloss`）。后者和训练侧 `training/katago/` 的特征逐平面一致，
  起点局的 score10 与 Python 参考实现逐位相同。
- **ONNX Runtime 在运行时才加载**：没有导入库，缺 `onnxruntime.dll` 是一句错误信息，不是启动失败。
  CUDA EP 和 CPU EP 都接上了，`capabilities` 报实际在用的那个；`--backend auto` 在没有 CUDA 时回落。
- **终局仍然精确**：剩 6 手时交给同一个解算器，给出每一手的精确目差（`visits=0`、`proven=true`）。
- **和最强主线模型的对局**：12 局全胜（64 visits 6–0、1000 ms/步 6–0，ONNX 侧当时还只有 CPU EP，
  主线是榜单第一的 `b10c128-s403675` 跑 CUDA）。这是强度信号，不是 Elo 标定：开局固定、样本小。

包里**没有模型，也没有 ONNX Runtime**——两样都自己准备（模型是外部网络的 `.onnx`，或训练侧导出的 KataGo 架构权重），取法和参数写在包里的 `README.txt`：
模型用 `--model` 指（默认可执行文件旁的 `model/numerith_fp32.onnx`），Runtime 从 NuGet 取
`Microsoft.ML.OnnxRuntime(.Gpu).Windows` 1.22.0 的 win-x64 包，DLL 放在引擎旁边或 `--runtime` 指的目录。

界面现在会列 `.onnx`：放进 `models/` 或 `model/` 即可，标签是 `[ONNX]`；选中后自动启动
`numerith_onnx_engine.exe`，切回 `.bin` 又会自动回到主线引擎。模型没有规则集输入，界面不猜它的
规则集；引擎默认 `nopass`，也可以先用 `ruleset` 换。

## 界面

在 1.3 的界面和交互上，加了两处：

- **ONNX 模型可以像 `.bin` 一样从菜单选**。扫描 `models/` 和 `model/`，`.onnx` 标成 `[ONNX]`；
  选中后自动启动 ONNX 引擎，切回 `.bin` 自动回主线引擎。规则集标签不猜：ONNX 文件没有
  SHUYINN 头，界面只写 `[ONNX]`。
- **删掉任何一手，开局的评估不再丢**。以前删除一手会按前序重建整棵树，而重建的起点是一个空的根
  节点——根的分析没被拷过去，于是回到第 0 手时左侧是空的。现在重建前先把原来的根整个搬过去。

## 包

- 发布页提供四个包：`shuyi-1.4-ui.zip`（`shuyi.exe` 和文档）、`shuyi-1.4-engine-cpu.zip`、
  `shuyi-1.4-engine-cuda.zip`（CUDA 12 运行时：`cudart64_12.dll`、`cublas64_12.dll`、
  `cublasLt64_12.dll`）、`shuyi-1.4-engine-onnx.zip`（ONNX 引擎，无模型、无 Runtime）。
- 三个引擎包里都是可执行文件：主线的 `shuyi_engine.exe`，ONNX 的 `numerith_onnx_engine.exe`；
  解压到 `shuyi.exe` 旁边即可，也可以在 `shuyi-ui.ini` 里用 `engine=` 指过去。界面只通过文本协议
  和引擎通信，这一版的引擎会报 `cells[].pv`（悬停预览的主变用它）。
- 权重不在包里：把 `b<blocks>c<channels>-s<steps>-d<data>.bin` 放进 `models/`；
  ONNX 模型（`.onnx`）放进 `models/` 或 `model/` 都可以。

**截图**

1.4 的界面和 1.3 相同：

![数弈 1.4](https://raw.githubusercontent.com/zhou-tian-xing/shuyi/main/docs/screenshot_1_3.png)
