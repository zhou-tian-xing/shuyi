# conclusions/ — 结论与证据

这里放跨实验的结论、证明见证和报告；只保留一份，不再散落在 `runs/` 里。

| 文件 | 内容 |
| --- | --- |
| [FINDINGS.md](FINDINGS.md) | 主线 MCTS 训练/搜索用对局测出来的结论，按时间追加到 2026-12-12 |
| [SYNC.md](SYNC.md) | 从训练服务器同步模型时的文件与 SHA-256 清单（`FINDINGS.md` 引用的模型校验依据） |
| [score_witnesses.txt](score_witnesses.txt) | 147 个终局见证，覆盖终局分 `P = -73..73`；证明与用法见 [`docs/A_VALUE_ANALYSIS.zh-CN.md`](../docs/A_VALUE_ANALYSIS.zh-CN.md) |
| [onnx_match/](onnx_match/) | 与 Numerith ONNX 引擎对照的手写对局报告；原始对局结果在 `runs/onnx_match/` |

其他说明：

- **`runs/` 里的实验报告**仍和原始数据放在一起（例如 `runs/probes/arena/*/REPORT.md`、`runs/archive/*/elo_gen_*/ELO_REPORT.md`），由对应脚本生成，不搬到这里。
- **当前强弱榜**是 `runs/leaderboard/leaderboard.md`（生成文件），按 `docs/MODELS.zh-CN.md` 使用。
- 历史运行报告和设计文档在 [`docs/reports/`](../docs/reports/) 与 [`docs/`](../docs/)。
- `data/` 现在只剩 `data/test_models/` 的两个回归测试夹具（`classic-v2.bin`、`blocking-v4.bin`）。
