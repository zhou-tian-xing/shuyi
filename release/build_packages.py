#!/usr/bin/env python3
"""Stage the release packages (a UI, headless engines, a source archive) and test them.

    python release/build_packages.py --version 1.4 --tag v1.4
    python release/build_packages.py --version 1.3 --tag v1.3 \
        --ui work/1.3/shuyi.exe --engine-cpu work/1.3/shuyi_engine.exe \
        --engine-cuda work/1.3-cuda/shuyi_engine.exe

Products, because the UI and the engine are separate programs:

    shuyi-<version>-ui.zip           the Win32 front end, its documentation and settings
    shuyi-<version>-engine-cpu.zip   headless CPU engine
    shuyi-<version>-engine-cuda.zip  headless CUDA engine (+ the MSVC runtime it needs)
    shuyi-<version>-engine-onnx.zip  headless ONNX score-network engine, no model inside
    shuyi-<version>-engine-prob.zip  headless traditional (probability-territory) engine

The UI package does not carry an engine: `shuyi_engine.exe` comes from one of the
engine packages and is unzipped next to `shuyi.exe`, which is what `engine=` in
shuyi-ui.ini points at.  The CPU and CUDA packages both name the binary
`shuyi_engine.exe`, so unpacking the CUDA one over the CPU one swaps the backend
without editing a config file; the ONNX route is a different program
(`numerith_onnx_engine.exe`) which the UI starts when an `.onnx` model is chosen,
and the traditional route is `shuyi_prob_engine.exe`.

Weights: since 1.5 the UI package can carry a release model in its `models/` folder
(`--model`), so a download of the UI plus one engine package is playable without
hunting for anything else.  Engine packages never carry one -- they stay
swappable, and a different weight only replaces a file next to the UI.
`--engine-onnx` decides whether the ONNX package exists at all (the older
versions predate that route).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# A release is tested the way a stranger's machine looks: the system directory and
# nothing else.  Inheriting this developer's PATH hid two missing runtimes once.
CLEAN_ENV = {
    "SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
    "PATH": os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32"),
}

INI = """# shuyi-ui.ini — 界面设置（相对本目录）
engine=shuyi_engine.exe
analysis_visits=512
play_visits=512
# A值：终局分数的平移量（终局 = 棋盘分 + A）。nopass 的标定值约 +0.48~+0.55。
a_value=0.5
ruleset=nopass
"""

COMMON_TAIL = """
一分钟上手
----------
1. 解压到任意目录。
2. 把引擎包也解压到这个目录（见下「引擎」），`shuyi_engine.exe` 要和 shuyi.exe 并排；
   解压工具要是先替你建了个同名子目录，把里面的文件挪出来。
3. 双击 shuyi.exe。左侧「AI评估」那一行显示这次搜索的量与速度，下面一行是状态；
   models/ 里这个包自带的权重会自动选中；把它删掉时界面会写「没有模型：把 .bin 放进 models/」。
4. 点棋盘落子；空格开始 / 暂停分析。开着分析时，落子或翻棋谱都会在新局面接着算；
   暂停时落子，新局面的数字也立刻显示（引擎的树跟着落子走了过去），再按空格从那继续。
5. 左侧是分析的结果（胜率、目差、选点、整盘棋的走势），右侧是棋谱树：
   ↑/↓ 或滚轮回溯（↓ 走主干），点节点跳过去，Delete 删掉一手和它后面的走法。
6. 文件菜单：新棋谱（清空）/ 保存棋谱（Ctrl+S）/ 载入棋谱 / 退出。棋谱是文本，分析一起存。
   会清空棋谱的操作都会先问一句（默认停在「否」）；关窗口时没保存的棋谱会问要不要存。
7. 对局菜单：新建人机对局（Ctrl+N，选引擎、每步预算（visits/步 或 s/步）、执红还是执黑、
   对局方式（分析模式把机器的搜索记进棋谱，genmove 只要着法）、是否从当前局面开始）、
   新建 AI 对局（两台引擎自己下棋：红黑各选引擎与模型，各给自己的每步预算，再选分析模式或
   genmove；整盘自动进行，不需要人）、认输、结束对局。人机对局中不画左侧面板，当前分值
   （局面分 + A值）画在底部栏；AI 对局里面板和标记照常显示。对局结束会弹窗，并把带分析的棋谱
   存进 对局 文件夹。
8. 分析菜单 → 自动分析：选起始手、结束手（默认 0 到最后一手）和每个点的预算（分析量 visits/点——
   算到这个局面一共这么多访问，带过来的访问算在里面，够了就直接下一步；时间 s/点、一选分析量——
   算到第一推荐拿到这么多访问），窗口从起始手沿主干一路算到结束手，每一步接着上一步的搜索树。
   改变局面的操作（落子、翻棋谱、换引擎或规则、新开一局、调 A值）会停下它；滚动棋谱列表、
   打开菜单或对话框不会。
9. 底部栏右侧写着这一局的双方：红块 vs 黑块，块里是这一侧的引擎或模型名，轮到哪一方走，那一块
   就有金色边。人机对局里你那一侧写「你」。这条信息存在棋谱里，所以重开一盘旧棋谱也还看得见。

引擎
----
界面不含搜索代码：搜索在引擎里，两个程序只通过文本协议通信。发布页上和界面包并排有四个
引擎包，主线的两个里面是 `shuyi_engine.exe`，要和 shuyi.exe 并排：

    shuyi-{version}-engine-cpu.zip    CPU 引擎，任何 x64 Windows 都能跑，无需额外组件
    shuyi-{version}-engine-cuda.zip   CUDA 引擎，需要 NVIDIA 驱动和 CUDA 12 运行时
    shuyi-{version}-engine-prob.zip   传统引擎（shuyi_prob_engine.exe），alpha-beta，不读网络
    shuyi-{version}-engine-onnx.zip   ONNX 引擎（numerith_onnx_engine.exe），另选

CPU/CUDA 两个包里都是 `shuyi_engine.exe`：先解压 CPU 的，想换 GPU 就把 CUDA 的覆盖上去。
也可以把引擎放在别处，在 shuyi-ui.ini 里写 engine=<路径>。任何实现了 ENGINE_PROTOCOL.md 的
程序都能配上——协议是纯文本的。

CUDA 版的前置条件是 `cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll` 在 PATH 或
引擎旁边（装 CUDA Toolkit 12.x 即可），VC++ 运行库随包附带。

数字怎么看
----------
* 棋盘上每个标记：上排胜率、中排访问数、下排预期终局分；**右上角小圆是要落的那颗子的数字**，
  圆的底色是行棋方的颜色。
* 鼠标停在某个标记上，数字收起来，棋盘改画引擎预期的主变：悬停那一手最深，往后逐手变淡，
  每一手右上角的明黄色小圆写着它是这条变化里的第几步。只有画出来的标记能这样预览。
  这条主变是引擎随分析报回来的（`cells[].pv`），所以要配对版本的引擎：太旧的引擎不报这个字段，
  标记和数字照常显示，悬停不会出线。
* 标记的颜色是胜率，已解算则是精确值；
* 已解算的显示目差（+3 / -12），因为胜率只有 0% 和 100%，分不出输 2 目和输 18 目；
* 没解算的显示胜率、访问数和均分；均分没有来源时显示 --，不会用胜率反推。
* 棋谱每行左边的小色块：这一手在己方视角下的变化——落这一手之后的胜率减落之前的胜率，
  涨 5 个百分点以上是蓝、差不多是绿；掉 20 个百分点是红、掉 40 个是紫，中间过渡。目差另算：
  掉 5 分是红、10 分是紫。两把尺子取更差的那个，所以胜率没动而分值掉 5 分照样是红。选中那一行时它也在。
* 走势图是整盘棋，第一列是空盘（空盘也是一个局面，有它自己的评估）；实线走主干，只在当前点的
  分叉处另画一支虚线变着——空盘上的分叉也一样；金色是目差，右侧有刻度。
  当前这一步用一条浅灰竖线标出；点图上任何一个点就跳到那一步，滚轮也能前后翻。
* 终局不盖任何东西：第一行是灰色的「终局」，下面写谁胜和最终分值，最后一手也有颜色。
* 最后一步是深色圆角圈（外面一圈浅色）；分析模式下棋谱接下来走的那一手用同色同形的粗轮廓线，
  这一局面其他的变着用细线。
* 走势图钉在左侧面板底部，最宽和面板一样、最多方的一块；窗口放大时两侧面板一起变宽。
* 没有对局时两边都由你落：窗口是复盘用的，不会替你走一步。对局进行中不画左侧面板和评估色块，
  棋谱照收——AI 算的那次搜索就是那个局面的分析，对局一结束整盘的数字一起回来。
"""

UI_README = """数弈 {version}
=========

双击 shuyi.exe 即可。界面不含任何搜索代码：引擎是旁边的 shuyi_engine.exe
（ONNX 模型则是 numerith_onnx_engine.exe），由 shuyi-ui.ini 里的 engine= 指定，
两个程序只通过文本协议通信。
""" + COMMON_TAIL + """
包里有什么
----------
* shuyi.exe             Win32 界面（管规则、状态、显示）
* models/               {model_note}
* shuyi-ui.ini          界面设置
* RULES.zh-CN.md       规则全文
* ENGINE_PROTOCOL.md   引擎协议（行协议 + JSON 分析流）
* LICENSE              MIT
* BUILD.txt            这次构建的 tag、commit、时间与每个文件的 sha256

包里没有引擎：它和界面分开发布，下载同版本的 `shuyi-{version}-engine-cpu.zip`、
`shuyi-{version}-engine-cuda.zip`、`shuyi-{version}-engine-prob.zip` 或
`shuyi-{version}-engine-onnx.zip`，解压到这里即可。CPU/CUDA 包给主线的 `shuyi_engine.exe`；
传统包给 `shuyi_prob_engine.exe`；ONNX 包给 `numerith_onnx_engine.exe`。

换模型
------
把任意 `b<blocks>c<channels>-s<steps>-d<data>.bin` 放进 models/，
菜单「引擎 → MCTS + 网络」里就会出现，不用重启，也不用改配置。
规则集必须匹配（nopass 的权重不能用在 classic 上），不匹配的模型会被拒绝加载。

ONNX 模型（`.onnx`）放进 `models/` 或 `model/` 也会出现在同一个菜单里，标成 `[ONNX]`；
选中它界面会自动改用 `numerith_onnx_engine.exe`，切回 `.bin` 又自动回主线引擎。
ONNX 文件没有规则集头，界面不猜它训练时用的规则（引擎默认 `nopass`）。
"""

ENGINE_README = """数弈 {version} — 无头引擎
=====================

这是引擎，没有界面。它说行协议（见 ENGINE_PROTOCOL.md），由调用方驱动：

    shuyi_engine.exe                 # 从 stdin 读命令，向 stdout 写回复
    1 protocol_version
    2 capabilities
    3 quit

一行一条命令，回复形如 `<序号> = <结果>`。分析结果也可以开成 JSON 流（stream=1）。

{engine_note}

可以怎么用
----------
* 和界面一起用：把 shuyi.exe 放在同一个目录，界面就会用它；界面只通过文本协议和引擎通信。
* 自己写前端（任意语言）的人：协议是纯文本，不链接任何库。
* 批量跑对局/评测的脚本。
* 想直接拿引擎做研究的人。

模型
----
引擎启动时没有模型，需要显式加载：

    set_model models/<name>.bin
    set_engine mcts_nn

权重是数据，不随引擎包发布：界面包里带着发布时选定的模型（`models/`），要换就换那一个
文件，或者从发布页找同名资产：
https://github.com/zhou-tian-xing/shuyi/releases
"""

ONNX_README = """数弈 {version} — ONNX 引擎后端
==========================

这是 ONNX 的分数网络引擎，没有界面，走行协议（ENGINE_PROTOCOL.md）。它和
`shuyi_engine.exe` 是两条独立的搜索实现：这一条用 PUCT 直接最大化预期目差
（`score/10` 为单位，`cpuct = 0.25`），评分与终局都用目差，胜率只是显示时的
`1/(1+exp(-score/4))`。终局在剩 6 手时交给精确解算。

**包里不带模型，也不带 ONNX Runtime。** 两样都自己准备。

模型
----
这个包不带模型。引擎吃 `.onnx`：外部 Numerith 的 FP32 网络，或者训练侧按 KataGo
架构导出的权重都能用。用 `--model` 或协议里的 `set_model` 指过去；默认依次找可执行
文件旁边的 `model/numerith_fp32.onnx`、当前目录。

和界面一起用时不需要命令行：把 `numerith_onnx_engine.exe` 放在 `shuyi.exe` 旁边，把
`.onnx` 放进 `models/` 或 `model/`，在「引擎 → MCTS + 网络」里选中它即可；界面会按
模型后缀自动启动这个引擎。界面不会猜 ONNX 的规则集，菜单里标成 `[ONNX]`。

ONNX Runtime
------------
引擎在运行时才加载 `onnxruntime.dll`（没有导入库，缺了就是一句错误信息）。从 NuGet
取一份对应平台的分发包，把 DLL 放在引擎旁边或 `--runtime` 指的目录：

* `Microsoft.ML.OnnxRuntime.Gpu.Windows` 1.22.0（win-x64）：`onnxruntime.dll`、
  `onnxruntime_providers_cuda.dll`、`onnxruntime_providers_shared.dll` 三件放一起，
  这样 GPU 能用；`--backend auto`（默认）在没有 CUDA 时回落到 CPU。
* `Microsoft.ML.OnnxRuntime` 1.22.0（win-x64）：只要 CPU 时取这一份。
* ORT 1.32 的 GPU 包面向 CUDA 13；要和 CUDA 12 搭配就用 1.22。

DLL 是 MSVC 构建的，干净的机器可能还要装 Visual C++ 2015–2022 运行库（x64）。

怎么跑
------
    numerith_onnx_engine.exe --model <path> --backend cuda --visits 64

    > 1 protocol_version
    < 1 = 2
    > 2 genmove red 64
    < 2 = ...

参数：

    --model <path>     .onnx 模型（默认 model/numerith_fp32.onnx，也可用 NUMERITH_ONNX_MODEL）
    --runtime <dir>    放 onnxruntime.dll 的目录
    --visits <n>       默认访问预算（64）
    --cpuct <value>    score/10 单位的 PUCT 常数（0.25）
    --a <value>        A 值（nopass 默认 0.5）
    --ruleset <name>   classic | blocking | nopass（默认 nopass）
    --threads <n>      ONNX Runtime 的 intra-op 线程数
    --backend <name>   cuda | cpu | auto（默认 auto）

协议是 v2 的全集，另加 `set_cpuct <value>`；`capabilities` 会报 `engine=numerith_onnx`、
`cuda=1 backend=cuda`（或 `cpu`）和当前的 `cpuct`。

限制
----
* 模型没有规则集输入，引擎无法核对它是给哪套规则训练的；默认 `nopass`，用 `--ruleset` 改。
  界面因此只把 `.onnx` 标成 `[ONNX]`，不替它声明规则集。
* 没有对称去重，也不做批量叶评估；CUDA EP 已接，DirectML/ROCm 没有。
"""

PROB_README = """数弈 {version} — 传统引擎（概率领地 alpha-beta）
=================================================

这是引擎，没有界面。它说和主线引擎同一份行协议（ENGINE_PROTOCOL.md）：

    shuyi_prob_engine.exe            # 从 stdin 读命令，向 stdout 写回复
    1 protocol_version
    2 capabilities
    3 quit

一行一条命令，回复形如 `<序号> = <结果>`。

它不是 MCTS，也不读神经网络：每一手按「概率领地」打分，再做 alpha-beta 搜索
（`capabilities` 报 `engine=shuyi_prob`、`display=search`、`model=0`、`stateless=1`）。
四种模式用 `set_mode v0|v4|v4e|v5` 选，默认 `v5`。它不产生逐格 ownership。

和界面一起用
------------
把 `shuyi_prob_engine.exe` 放在 shuyi.exe 旁边，菜单「引擎 → 传统引擎」里就会列出它
（也可以在 shuyi-ui.ini 里写 `engine=shuyi_prob_engine.exe`）。这时左侧面板切成搜索面板：
最佳着法、主变、节点数、深度、分值；棋盘上的标记和主变预览照常，但没有「预测 ownership」。
「当前 ownership」不依赖引擎，仍然可用。

也可以把 `engine=` 指向它，单独当一个引擎用：界面只通过文本协议和引擎通信。

它读的是局面本身，不留搜索树：同一个局面、同样的访问预算，答案每次一样。
所以 `report` 只回报上一次分析的结果，`set_hover` 不起作用（没有子节点的图可报）。
"""


def git(*rest: str) -> str:
    try:
        return subprocess.run(["git", *rest], cwd=REPO, capture_output=True, text=True,
                              timeout=15).stdout.strip()
    except Exception:  # noqa: BLE001 - packaging must work without git too
        return "unknown"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pe_has_symbol_table(path: Path) -> bool:
    """Whether a PE image carries a COFF symbol table (MinGW without -s does)."""
    try:
        with path.open("rb") as handle:
            dos = handle.read(0x40)
            if len(dos) < 0x40 or dos[:2] != b"MZ":
                return False
            pe = int.from_bytes(dos[0x3C:0x40], "little")
            handle.seek(pe)
            header = handle.read(24)
    except OSError:
        return False
    if len(header) < 24 or header[:4] != b"PE\0\0":
        return False
    # COFF header: Machine(2) Sections(2) TimeDateStamp(4) SymbolTable(4) Symbols(4) ...
    pointer = int.from_bytes(header[12:16], "little")
    count = int.from_bytes(header[16:20], "little")
    return pointer != 0 and count != 0


def strip_staged_binaries(stage_dir: Path) -> None:
    """Strip only the copies that go into the release package.

    This is the release-time counterpart of the linker's -s.  The MinGW UI and CPU
    engine otherwise keep a COFF symbol/string table (~1.9 MB in shuyi.exe) that a
    debugger can use.  The build tree must keep it -- only the staged copies are
    stripped, before BUILD.txt records their hashes.  MSVC binaries have no COFF
    symbol table (their PDB stays beside the build), so they are left alone.
    """
    strip = shutil.which("strip")
    for path in sorted(stage_dir.rglob("*.exe")):
        if not pe_has_symbol_table(path):
            continue
        if strip is None:
            raise SystemExit(f"{path.name}: has a MinGW symbol table but strip was not found; "
                             "install binutils or pass a -s build")
        subprocess.run([strip, "--strip-all", str(path)], check=True)
        if pe_has_symbol_table(path):
            raise SystemExit(f"{path.name}: strip ran but the COFF symbol table is still there")
        print(f"stripped {path.name}: {path.stat().st_size} bytes")


def find_cuda_engine() -> Path | None:
    """Where the CUDA engine is, or None.

    The CUDA build tree has to live outside the repository: nvcc cannot read the
    project's non-ASCII directory name, so it is built through an ASCII mirror.
    `build-cuda` in the repository is a junction to that tree, which is what the
    first candidate follows; the second is the tree itself, for a checkout whose
    junction was never made.
    """
    for candidate in (REPO / "build-cuda" / "shuyi_engine.exe",
                      REPO.parent / "shuyi_cuda" / "build" / "shuyi_engine.exe"):
        if candidate.is_file():
            return candidate
    return None


def variant_spec(ui: Path | None, cpu: Path | None, cuda: Path | None,
                 onnx: Path | None, prob: Path | None = None) -> dict:
    """The packages this run produces; a missing binary drops its package."""
    specs: dict[str, dict] = {}
    if ui is not None:
        specs["ui"] = {"ui": ui, "engine": None, "onnx": False, "prob": False}
    if cpu is not None:
        specs["engine-cpu"] = {"ui": None, "engine": cpu, "onnx": False, "prob": False}
    if cuda is not None:
        specs["engine-cuda"] = {"ui": None, "engine": cuda, "onnx": False, "prob": False}
    if onnx is not None:
        specs["engine-onnx"] = {"ui": None, "engine": onnx, "onnx": True, "prob": False}
    if prob is not None:
        specs["engine-prob"] = {"ui": None, "engine": prob, "onnx": False, "prob": True}
    return specs


def stage(stage_dir: Path, ui: Path | None, engine: Path | None, onnx: bool,
          model: Path | None, cuda: bool, runtime: list[Path], version: str,
          tag: str, prob: bool = False) -> None:
    stage_dir.mkdir(parents=True)
    if prob:
        # The traditional engine is its own program with its own name: the window
        # discovers `shuyi_prob_engine.exe` next to `shuyi.exe`, so the package has to
        # keep that name -- unzipped into the UI's folder it appears in the menu.
        shutil.copy2(engine, stage_dir / "shuyi_prob_engine.exe")
        shutil.copy2(REPO / "protocol" / "ENGINE_PROTOCOL.md", stage_dir / "ENGINE_PROTOCOL.md")
        shutil.copy2(REPO / "LICENSE", stage_dir / "LICENSE")
        (stage_dir / "README.txt").write_text(PROB_README.format(version=version),
                                              encoding="utf-8")
    elif onnx:
        shutil.copy2(engine, stage_dir / "numerith_onnx_engine.exe")
        shutil.copy2(REPO / "protocol" / "ENGINE_PROTOCOL.md", stage_dir / "ENGINE_PROTOCOL.md")
        shutil.copy2(REPO / "LICENSE", stage_dir / "LICENSE")
        (stage_dir / "README.txt").write_text(ONNX_README.format(version=version),
                                              encoding="utf-8")
    elif engine is not None:
        shutil.copy2(engine, stage_dir / "shuyi_engine.exe")
        for dll in runtime:
            shutil.copy2(dll, stage_dir / dll.name)
        shutil.copy2(REPO / "protocol" / "ENGINE_PROTOCOL.md", stage_dir / "ENGINE_PROTOCOL.md")
        shutil.copy2(REPO / "LICENSE", stage_dir / "LICENSE")
        engine_note = ("CUDA 引擎。**前置条件：CUDA 12 运行时**（cudart64_12.dll、"
                       "cublas64_12.dll、cublasLt64_12.dll 必须在 PATH 或本目录），另有 NVIDIA 驱动；"
                       "VC++ 运行库已随包附带" if cuda
                       else "CPU 引擎（任何 x64 Windows 都能跑，无需额外组件）")
        (stage_dir / "README.txt").write_text(
            ENGINE_README.format(version=version, engine_note=engine_note), encoding="utf-8")
    else:
        assert ui is not None
        shutil.copy2(ui, stage_dir / "shuyi.exe")
        (stage_dir / "shuyi-ui.ini").write_text(INI, encoding="utf-8")
        shutil.copy2(REPO / "docs" / "RULES.zh-CN.md", stage_dir / "RULES.zh-CN.md")
        # The folder exists even when it is empty: the UI scans it, and a README in
        # it says where weights come from -- an absent folder looks like a mistake.
        (stage_dir / "models").mkdir()
        if model is not None:
            shutil.copy2(model, stage_dir / "models" / model.name)
            model_note = f"{model.name}（随包）"
        else:
            model_note = "不含权重，见项目发布页"
            (stage_dir / "models" / "README.txt").write_text(
                "把权重放进这个目录：b<blocks>c<channels>-s<steps>-d<data>.bin\n\n"
                "ONNX 模型（.onnx）也可以放在这里，或放在旁边的 model/ 目录；界面会把它标成\n"
                "[ONNX]，选中后自动使用 numerith_onnx_engine.exe。ONNX 文件没有规则集头，\n"
                "界面不会替它猜规则。\n\n"
                "模型不随这个包发布，在发布页单独下载：\n"
                "https://github.com/zhou-tian-xing/shuyi/releases\n\n"
                "规则集必须和棋局匹配（nopass 的权重不能用 classic 局面），页面上标了每个\n"
                "权重对应的规则集；不匹配的模型会被拒绝加载。\n",
                encoding="utf-8")
        shutil.copy2(REPO / "protocol" / "ENGINE_PROTOCOL.md", stage_dir / "ENGINE_PROTOCOL.md")
        shutil.copy2(REPO / "LICENSE", stage_dir / "LICENSE")
        (stage_dir / "README.txt").write_text(
            UI_README.format(version=version, model_note=model_note), encoding="utf-8")

    # The release is the only place -s is wanted: developer builds keep their
    # symbols for debuggers and crash dumps.  The hashes below cover what ships.
    strip_staged_binaries(stage_dir)

    lines = [f"数弈 {version} build",
             f"version  {version}",
             f"tag      {tag}",
             f"commit   {git('rev-parse', f'{tag}^{{commit}}')}",
             f"date     {subprocess.run(['powershell', '-NoProfile', '-Command',
                                        'Get-Date -Format o'], capture_output=True, text=True,
                                       timeout=20).stdout.strip() or 'unknown'}"]
    for path in sorted(stage_dir.rglob("*")):
        if path.is_file() and path.name != "BUILD.txt":
            lines.append(f"sha256  {digest(path)}  {path.relative_to(stage_dir).as_posix()}")
    (stage_dir / "BUILD.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def env_for(cuda_bin: Path | None) -> dict:
    """A stranger's machine: system directory, plus the documented CUDA prerequisite."""
    env = dict(CLEAN_ENV)
    if cuda_bin is not None:
        env["PATH"] = env["PATH"] + os.pathsep + str(cuda_bin)
    return env


def smoke(stage_dir: Path, ui: bool, onnx: bool, cuda: bool, model: Path | None,
          cuda_bin: Path | None, prob: bool = False) -> None:
    """Run the packaged binaries exactly as a user would."""
    env = env_for(cuda_bin)
    if prob:
        stream = "1 protocol_version\n2 capabilities\n3 quit\n"
        proc = subprocess.run([str(stage_dir / "shuyi_prob_engine.exe")], cwd=stage_dir,
                              input=stream, capture_output=True, text=True, timeout=120,
                              env=env, encoding="utf-8", errors="replace")
        if proc.returncode:
            raise SystemExit(f"{stage_dir.name}: engine exit {proc.returncode}: {proc.stderr[:400]}")
        if "engine=shuyi_prob" not in proc.stdout or "1 = 2" not in proc.stdout:
            raise SystemExit(f"{stage_dir.name}: not the traditional engine: {proc.stdout[:300]}")
        if "display=search" not in proc.stdout or "model=0" not in proc.stdout:
            raise SystemExit(f"{stage_dir.name}: unexpected capabilities: {proc.stdout[:300]}")
        return
    if onnx:
        # No runtime DLL and no model are staged, so the binary is checked on what
        # the package promises: it starts, and it is the ONNX front end.
        for forbidden in ("onnxruntime.dll", "numerith_fp32.onnx"):
            if (stage_dir / forbidden).exists():
                raise SystemExit(f"{stage_dir.name}: {forbidden} must not be in the package")
        help_run = subprocess.run([str(stage_dir / "numerith_onnx_engine.exe"), "--help"],
                                  cwd=stage_dir, capture_output=True, text=True, timeout=60,
                                  env=env)
        if help_run.returncode or "usage: numerith_onnx_engine" not in help_run.stderr:
            raise SystemExit(f"{stage_dir.name}: engine did not start: "
                             f"{help_run.returncode} {help_run.stderr[:300]}")
        runtime = REPO / "numerith_onnx" / "runtime"
        model_path = REPO / "numerith_onnx" / "model" / "numerith_fp32.onnx"
        # The developer machine has both, and then the packaged binary is driven
        # over the protocol for real; elsewhere the --help check above is all.
        # It runs from a copy under %TEMP% because the engine converts argv with
        # the process locale and this checkout's own path is not ASCII.
        if (runtime / "onnxruntime.dll").is_file() and model_path.is_file():
            with tempfile.TemporaryDirectory() as scratch_text:
                scratch = Path(scratch_text)
                shutil.copy2(stage_dir / "numerith_onnx_engine.exe",
                             scratch / "numerith_onnx_engine.exe")
                (scratch / "model").mkdir()
                shutil.copy2(model_path, scratch / "model" / model_path.name)
                (scratch / "runtime").mkdir()
                for name in ("onnxruntime.dll", "onnxruntime_providers_shared.dll"):
                    if (runtime / name).is_file():
                        shutil.copy2(runtime / name, scratch / "runtime" / name)
                stream = "1 protocol_version\n2 capabilities\n3 quit\n"
                proc = subprocess.run([str(scratch / "numerith_onnx_engine.exe"),
                                       "--backend", "cpu"],
                                      cwd=scratch, input=stream, capture_output=True, text=True,
                                      timeout=300, env=env, encoding="utf-8", errors="replace")
                if proc.returncode:
                    raise SystemExit(f"{stage_dir.name}: ONNX engine exit {proc.returncode}: "
                                     f"{proc.stderr[:400]}")
                if "engine=numerith_onnx" not in proc.stdout or "1 = 2" not in proc.stdout:
                    raise SystemExit(f"{stage_dir.name}: not an ONNX v2 engine: {proc.stdout[:300]}")
        return

    if ui:
        if (stage_dir / "shuyi_engine.exe").exists():
            raise SystemExit(f"{stage_dir.name}: the engine must not be in the UI package")
        menu = stage_dir / "_menu.txt"
        run = subprocess.run([str(stage_dir / "shuyi.exe"), "--dump-models", str(menu)],
                             cwd=stage_dir, capture_output=True, text=True, timeout=120,
                             env=env)
        if run.returncode:
            raise SystemExit(f"{stage_dir.name}: UI exit {run.returncode}")
        text = menu.read_text(encoding="utf-8", errors="replace") if menu.is_file() else ""
        menu.unlink(missing_ok=True)
        if model is not None and model.name not in text:
            raise SystemExit(f"{stage_dir.name}: UI did not list {model.name}: {text[:300]}")
        return

    commands = ["protocol_version", "capabilities"]
    if model is not None:
        commands += [f"set_model models/{model.name}", "set_engine mcts_nn"]
    commands.append("quit")
    stream = "".join(f"{i} {c}\n" for i, c in enumerate(commands, 1))
    proc = subprocess.run([str(stage_dir / "shuyi_engine.exe")], cwd=stage_dir, input=stream,
                          capture_output=True, text=True, timeout=120, env=env,
                          encoding="utf-8", errors="replace")
    if proc.returncode:
        raise SystemExit(f"{stage_dir.name}: engine exit {proc.returncode}: {proc.stderr[:400]}")
    if "1 = 2" not in proc.stdout:
        raise SystemExit(f"{stage_dir.name}: engine did not answer protocol v2: {proc.stdout[:300]}")
    if f"cuda={int(cuda)}" not in proc.stdout:
        raise SystemExit(f"{stage_dir.name}: expected cuda={int(cuda)}: {proc.stdout[:300]}")


def zip_dir(stage_dir: Path, archive: Path) -> None:
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(stage_dir.rglob("*")):
            if path.is_file():
                handle.write(path, path.relative_to(stage_dir.parent))


def resolve(path: Path | None) -> Path | None:
    if path is None:
        return None
    return path if path.is_absolute() else (REPO / path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="1.6", help="version string in names and READMEs")
    parser.add_argument("--tag", default="v1.6", help="git tag the sources come from")
    parser.add_argument("--ui", type=Path, default=Path("build/shuyi.exe"))
    parser.add_argument("--engine-cpu", type=Path, default=Path("build/shuyi_engine.exe"))
    parser.add_argument("--engine-cuda", type=Path, default=None,
                        help="CUDA engine (default: build-cuda/shuyi_engine.exe if present)")
    parser.add_argument("--engine-onnx", type=Path, default=None,
                        help="ONNX engine to package (default: none -- older versions lack it)")
    parser.add_argument("--engine-prob", type=Path, default=None,
                        help="the traditional engine to package (default: none)")
    parser.add_argument("--model", type=Path, default=None,
                        help="weight to ship inside the UI package (default: none)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--cuda-bin", type=Path, default=Path("E:/CUDA/v12.4/bin"),
                        help="directory holding cudart64_12.dll and cublas64_12.dll")
    parser.add_argument("--no-ui", action="store_true", help="skip the UI package")
    parser.add_argument("--no-engine-cpu", action="store_true", help="skip the CPU engine package")
    parser.add_argument("--no-engine-cuda", action="store_true", help="skip the CUDA engine package")
    args = parser.parse_args()

    version = args.version
    model = resolve(args.model)
    if model is not None and not model.is_file():
        raise SystemExit(f"model not found: {model}")
    cuda_engine = resolve(args.engine_cuda) if args.engine_cuda else find_cuda_engine()
    if args.no_engine_cuda:
        cuda_engine = None
    specs = variant_spec(None if args.no_ui else resolve(args.ui),
                         None if args.no_engine_cpu else resolve(args.engine_cpu),
                         cuda_engine,
                         resolve(args.engine_onnx),
                         resolve(args.engine_prob))
    for name, spec in specs.items():
        for key in ("ui", "engine"):
            if spec[key] is not None and not spec[key].is_file():
                raise SystemExit(f"{name}: missing {spec[key]}")

    out = (args.out or (REPO / "dist" / version)).resolve()
    # Staging clears its directory before copying; a source binary kept inside the
    # output tree would be deleted on the way past it.
    for name, spec in specs.items():
        for key in ("ui", "engine"):
            source = spec[key]
            if source is not None and out in source.resolve().parents:
                raise SystemExit(f"{name}: {source} lives inside {out}; move it out first")
    out.mkdir(parents=True, exist_ok=True)
    if git("status", "--porcelain"):
        print("note: the tree has uncommitted changes; the packages record the tag, not the files")

    system32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    # CUDA itself is NOT bundled: cublasLt64_12.dll alone is 473 MB, an absurd
    # download for a 4 MB program.  It is a documented prerequisite instead, and
    # the smoke test runs the CUDA package with that prerequisite on PATH -- which
    # is what a machine that followed the README looks like.
    runtime = []
    for name in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        candidate = system32 / name
        if not candidate.is_file():
            raise SystemExit(f"MSVC runtime not found: {candidate}")
        runtime.append(candidate)

    ships_cuda = specs.get("engine-cuda", {}).get("engine") is not None
    cuda_path = specs["engine-cuda"]["engine"] if ships_cuda else None

    for name, spec in specs.items():
        cuda = spec["engine"] is not None and spec["engine"] == cuda_path
        stage_dir = out / f"shuyi-{version}-{name}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage(stage_dir, spec["ui"], spec["engine"], spec["onnx"], model, cuda,
              runtime if cuda else [], version, args.tag, spec["prob"])
        smoke(stage_dir, spec["ui"] is not None, spec["onnx"], cuda, model,
              args.cuda_bin if cuda else None, spec["prob"])
        archive = out / f"shuyi-{version}-{name}.zip"
        archive.unlink(missing_ok=True)
        zip_dir(stage_dir, archive)
        print(f"{archive.name:34s} {archive.stat().st_size / 1024 / 1024:6.1f} MB  smoke ok")

    source_zip = out / f"shuyi-{version}-source.zip"
    subprocess.run(["git", "archive", "--format=zip", f"--prefix=shuyi-{version}/",
                    "-o", str(source_zip), args.tag], cwd=REPO, check=True)
    print(f"{source_zip.name:34s} {source_zip.stat().st_size / 1024 / 1024:6.1f} MB  from {args.tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
