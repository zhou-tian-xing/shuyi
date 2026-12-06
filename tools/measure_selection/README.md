# 选点规则对照：`genmove` vs 面板（analysis）

同一个引擎、同一个模型、同一份 config、同样的 visits，**唯一的差别是"从根的子节点里挑哪一个下"**：

| 名字 | 规则 |
| --- | --- |
| `genmove` | 引擎自己落子的规则：已解算的优先，否则**访问数最多**的那个 |
| `analysis` | 界面面板展示的规则：已解算的优先，否则 **Wilson 95% 下界最高**，平局比目差，再平局用引擎的选点 |

为什么要量：界面把面板的排序当成"推荐选点"显示给用户。如果面板的规则比引擎自己落子的规则差，
那么界面上标出来的"最佳一手"就是错的——它看起来更可信（有置信下界），实际更弱。

## 用法

```bash
# 对下
python tools/measure_selection/selection_match.py --model <net.bin> --games 16 --visits 512

# 只汇总某个结果文件（不需要引擎）
python tools/measure_selection/analyze_results.py tools/measure_selection/results512.jsonl

# 审计结果文件：合法性、计分、样本是否符合声明、每一处分歧是否满足两侧规则
python tools/measure_selection/audit_games.py tools/measure_selection/results512.jsonl

# 把某一局里每一处分歧摆出来，看两边各自的选点
python tools/measure_selection/inspect_positions.py --results results512.jsonl --every 4 --visits 512 --model <net.bin>
```

规则（nopass）、计分和 A 都复用 `numerith_onnx/tools/match_mainline.py`，引擎进程走
`protocol/tests/engine_client.py`，这样两边共享同一个"谁赢"的定义。

`cfg/` 是那次实验用的四份引擎配置（`root8/root16/w8/w32`：根宽度与总宽度的四种组合），
不是引擎默认配置，别拿它们当 `config/shuyi.cfg` 用。

## 已存的结果（512 visits，16 局）

`results512.jsonl`（2026-12-05，16 局、864 手，`files`/`openings` 见下）：

- **genmove 12 : analysis 4**，无和棋，折算约 +191 Elo。**但这 16 局只有 8 局是独立的**：4 个开局
  （`empty`、`a1`、`e5` 两种手数）× 两种颜色，引擎确定，重复局完全相同。有效样本 **6 : 2**。
- 864 手里有 **130 处分歧**；`audit_games.py` 的三项检查：

  | 指标 | 值 |
  | --- | --- |
  | 面板选点的 Wilson 下界更高 | 130 / 130 |
  | 引擎选点的访问数更高 | 128 / 130 |
  | 平均胜率差（面板 − 引擎） | +8.1 个点 |
  | 平均访问数差（引擎 − 面板） | +94 次 |

结论：**面板的排序系统性地偏好"访问少、胜率估计高"的子节点**，用噪声压过了搜索真正花预算的那一项。

**这个结论已经变成了改动**：commit `c0f4b07`（2026-12-05 12:13）把 `选点` 列表改成按访问量排序
（已解算按精确结果优先，平局用引擎代表点，胜率只作最后 tiebreak），悬停主变同一规则，标记颜色改成
相对"最优评估"。所以这批结果是**修之前**的证据，`selection_match.py` 现在的用途是回归验证——
改界面排序之后再跑一次，genmove 与面板应当基本重合（只剩已解算的 tiebreak 差异）。

## 已知缺陷

- 结果文件里**没有记模型名和 visits**（只有 `opening`、`moves`、`winner`、`total`、`disagreements`、
  `gen_is_red`），provenance 只能靠文件时间和文件名（`results512` = 512 visits）推。重跑时应该写进去。
- 同一批结果里**重复局没有去重**：16 局实际只有 8 个不同结局，按 16 算 CI 会高估精度。
- 16 局的 95% CI 是 [0.505, 0.898]（按 16 算；按 8 算更宽），只够说明"面板不优于引擎"，给不出准确差距。
