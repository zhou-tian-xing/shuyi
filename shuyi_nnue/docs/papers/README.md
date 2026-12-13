# 论文存档

## Rapfi（五子棋 NNUE 蒸馏）

`rapfi-gomoku-2503.13178.pdf`

> Zhanggen Jin, Haobin Duan, Zhiyang Hang.
> *Rapfi: Distilling Efficient Neural Network for the Game of Gomoku.*
> arXiv:2503.13178, 2025-03-17. 许可证 CC BY 4.0.
> <https://arxiv.org/abs/2503.13178>

一期设计（`../DESIGN.zh-CN.md`）从这篇论文取了三件事：

1. **用 CNN/搜索教 NNUE**：先有大网络（这里是训练服务器上的 v5 trunk，即
   `tf2-b12c336nbt2`），再把它的判断蒸馏进一个能在 CPU 上跑的模式码本网络。
   论文用 ResNet 教 pattern codebook；本项目用 v5 的 policy/value/score 头
   （`python/tools/distill_data.py`、`relabel_teacher.py`）。
2. **模式码本 + 增量更新 + α-β**：论文证明在无 GPU 的机器上，这条路能超过
   KataGo 系（Katagomo）约 400 Elo。本项目据此把全部规则特征压缩成半径 1 的
   十字（`include/shuyi_nnue/pattern.h`），每步只需刷新 5 格。
3. **混合精度与吞吐**：论文的 int16/int8 混合量化与 AVX2 内核是 150k nps 目标
   的来源；本项目一期只做 int16 码本 + float32 头（`DESIGN.zh-CN.md` §4.1）。

论文里被本项目**明确舍弃**的两项，理由记在 `DESIGN.zh-CN.md` §3.3 与 §4.1：
depthwise 3×3（数弈的半径 2 交互已被"两子共享十字"捕获）、value grouping 的
star block（论文 Table 3 自己测出去掉它更快更准）。

引用格式：

```bibtex
@misc{jin2025rapfi,
  title  = {Rapfi: Distilling Efficient Neural Network for the Game of Gomoku},
  author = {Jin, Zhanggen and Duan, Haobin and Hang, Zhiyang},
  year   = {2025},
  eprint = {2503.13178},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI}
}
```
