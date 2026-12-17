# runs/ — 训练与评测的全部输出

除本 README 外，这个目录**不入库**（见 `.gitignore`）：里面是二进制权重、自对弈数据、日志和评测
结果，都可以由 `training/` 下的脚本重新生成。人写的说明在 `docs/`。

## 选模型看哪里

- **权重**在 `runs/training/<run>/gen_XXX/models/`（每个 run 的 `manifest.json` 或
  `generations.jsonl` 记着来历）。
- **强弱**看 `runs/leaderboard/leaderboard.md` 和 `matches_<visits>.csv`；榜单本身
  不存权重，先在榜单里选名字，再到 `runs/training/` 找同名文件。

完整的模型选择、命名规则和网络设计见
[`../docs/MODELS.zh-CN.md`](../docs/MODELS.zh-CN.md)。

## 命名约定

1. **一个 run 一个目录**，目录名固定三段：

   ```
   <arch>-<ruleset>-<YYYYMMDD>        例：b4c32-nopass-20261124
   ```

   架构和规则集说明这个 run **是什么**，日期把两次同形状的 run 分开。别的东西
   不进名字——尤其不要 `run_20261122_182132` 这种时间戳、也不要 `blk1`、`smoke4`
   这种只有当时看得懂的代号。

2. **模型文件一律**：

   ```
   b<blocks>c<channels>-s<optimizer steps>-d<training samples>.bin
   例：b4c32-s34760-d470705.bin
   ```

   规则集**不进文件名**（它是模型头第 33 字节）。一代只写一个文件：
   2026-11-24 起 `pipeline.py` 把训练出的 `candidate.bin` 直接 **move** 成上面的
   名字，不再留 `gen_XXX/candidate.bin` 这种第二种写法。唯一的例外是发布副本
   （见第 4 条）。

3. **数据分片**保持 `gen_XXX/selfplay/shard_XXX.bin`：它属于哪一代写在路径里，
   再在名字里重复一遍没有意义。

4. **`s`/`d` 是整条链的累计值**，不是"这次训练"的计数：接着
   `b4c32-s34760-d470705` 训出来的 gen0 是 `-s36776-`。历史文件已用
   `training/rename_models.py` 对齐，所以 `training/b4c32-blocking-20261123`
   的第三代即 `b4c32-s42012-d595499.bin`。源码树没有 `models/`，发布副本由打包脚本
   放进界面包。

5. **同一份权重只出现一次**：`runs/training/<run>/models/` 只留产出副本；发布时再由
   打包脚本复制进界面包的 `models/`。界面菜单按内容去重。

## 布局

以下以示例说明目录结构（2026-11 快照）；完整的 run 列表以本地 `runs/training/` 为准。

```
runs/
├── training/                       真正用来出模型的 run（独立记录，不做去重/删除）
│   ├── b4c32-blocking-20261122/    blk1：阻挡规则 6 代，b4c32 第一代基线
│   ├── b4c32-blocking-20261123/    acon：A 进网络（v4）+ 热启动，4 代
│   └── b6c96-nopass-20261124/      两小时试水：nopass，随机起步，5 代
├── nnue/                           shuyi_nnue 的产物，按类型分目录
│   ├── models/                     导出的 SHUYINUE 模型（测试/默认配置引用的）
│   ├── checkpoints/                PyTorch 检查点
│   ├── corpora/                    训练语料 .npz
│   ├── shards/                     原始自对弈分片 .zst
│   └── matches/                    对局原始 JSON
├── eval/                           按预算组织的两两对局原始结果（排行榜/报告的数据）
├── leaderboard/                    榜单表、来源账本、历史榜与旧源数据
├── probes/                         一次性测量输出，纯记录，不参与训练
│   ├── arena/                      横向对局矩阵（blocking / blocking512 / probe）
│   ├── avalue/                     A 值标定（komi 扫描）
│   ├── branching/                  分支因子测量
│   ├── elo/                        早期 elo 合并结果
│   ├── a_balance/ cpuct/ utility/  搜索/效用/A 值对照
│   ├── eval_a1/                    A=1 的三份对照对局
│   └── teacher_ab/                 教师访问预算 A/B 实验
├── onnx_match/                     与 Numerith ONNX 对照的原始结果（手写摘要见 conclusions/）
├── analysis/                       分析用样本和计划
└── archive/                        已结束的历史 run，不再追加
    ├── b2c16-classic-20261122/     onehour：16×2，15 代
    ├── b10c128-classic-20261122/   b10c128 三小时（结论：容量不是瓶颈）
    ├── b4c32-classic-20261122/     srv1：b4c32 经典规则，7 代
    ├── b6c64-classic-20261122/     v3fix：目标里加位置信息后的修复 run
    └── …
```

跨实验的结论和终局见证不在 `runs/` 里：它们在仓库根目录的 [`conclusions/`](../conclusions/README.md)
（`FINDINGS.md`、`SYNC.md`、`score_witnesses.txt`、`onnx_match/` 摘要）。回归测试夹具有两个：
仓库根 `fixtures/` 下的 `classic-v2.bin` 与 `blocking-v4.bin`。

## shuyi_nnue 产物

`runs/nnue/` 是 `shuyi_nnue/` 的语料、模型和检查点，按 `models/`、`checkpoints/`、
`corpora/`、`shards/`、`matches/` 分目录。格式与命名见
[`../shuyi_nnue/README.md`](../shuyi_nnue/README.md)。它和主线 MCTS 训练产物分开：
主线模型名是 `b<blocks>c<channels>-s<steps>-d<samples>.bin`，NNUE 模型是 `SHUYINUE`。
原始分片目前只保留 `.zst` 压缩文件，需要时解压；`build/shuyi_nnue/runs` 不再使用。

## 训练 run 一览

| 目录 | 规则 | 时间 | 代 | 模型 | 结论 / 备注 |
| --- | --- | --- | ---: | --- | --- |
| `training/b4c32-blocking-20261122` | blocking | 11-22 23:30 → 11-23 00:49 | 6 | `b4c32-s5960…` … `b4c32-s34760-d470705` | 第一次 b4c32 链式训练；`s34760` 是随后 3 小时 run 的热启动模型。manifest 只记录了 5 代（第 6 代训练完、模型已产出，进程在写 manifest 前被停掉）。 |
| `training/b4c32-blocking-20261123` | blocking | 11-23 23:00 → 11-24 01:13 | 4 | `b4c32-s7252-d202770`（累计口径 = `models/b4c32-s42012-d595499`） | A 进网络（`SHUYINN4`）第一次真训练：热启动 5e-4，gen0 对 `s34760` 0.675。ELO 池内 −140/−91/+112/+119，即没有稳定爬升。 |
| `training/b6c96-nopass-20261124` | nopass | 11-24 11:36 → 13:14 | 5 | `b6c96-s13520-d183077` | 2 小时试水：**b6c96 从随机起步，每代都比上一代强**（0.917 / 0.642 / 0.808 / 0.725，120 局 @1024 visits），池内 ELO −401 → −133 → −13 → +226 → **+321**（512 visits，CI 不重叠）。700 局/代、1024 visits，1h38m 跑完 5 代。 |

`runs/training/*/elo/` 是每一代的池内 ELO；`gen_XXX/arena/match.json` 是与上一代的
对局记录；`manifest.json` 是唯一的权威索引（--resume 依赖它）。

## 归档 run 一览

| 目录 | 当时名字 | 规则 | 模型 | 为什么在这 |
| --- | --- | --- | --- | --- |
| `archive/b2c16-classic-20261122` | onehour | classic | `models/gen_000.bin`（无 s/d 可考） | 2026-11-22 01:42 的一小时 run，15 代。当时代码不记录 steps/data，所以名字无法规范化，保留原文件名并在此说明。 |
| `archive/b10c128-classic-20261122` | b10c128_3h | classic | `b10c128-s105750-d2340000` | 10 块 128 通道，3 小时；蒸馏固定 teacher，结论是“目标不可学”而非容量不足。 |
| `archive/b4c32-classic-20261122` | srv1 | classic | `b4c32-s7960…` `s15600…` `s23240…` | 7 代，但 gen2–gen6 的权重字节完全相同（同数据同种子重复训练），只留三份不同的。 |
| `archive/b6c64-classic-20261122` | v3fix | classic | `b6c64-s1120-d15600` | 价值目标加入位置信息后的验证 run。 |

## 2026-11-24 整理记录

**做了什么**

- 旧布局 `runs/<ruleset>/<name>/`（blocking/blk1、classic/ 空目录）改成
  `runs/training/<arch>-<ruleset>-<date>/`，`pipeline.py` 与
  `run_generation.sh` 的默认 run 目录同步改成这个形状。
- 从服务器拉回来时按 `gen_000.bin` 落地的四个模型，改成 manifest 里的规范名
  `b4c32-s2016-d77976 / s5096-d119573 / s6174-d161173 / s7252-d202770`。
- `docs/reports/` 里的 run 数据（`b10c128_run/`、`onehour_run/`、`srv1_run/`、
  `v3fix_run/`、`elo_results.csv`）搬到 `runs/archive/`；`docs/reports/` 现在只
  放人写的报告。顺带发现并合并了一份 16 MB 的重复副本（`runs/archive/docs_reports/`）。
- `models/` 只留当前发的两个模型 + 两个测试夹具
  （`shuyi_resnet_v1/v2.bin`：`SHUYINN2` + 19 平面，`engine/tests` 和
  `protocol/tests` 直接用它们当 A-blind / classic 的样本，不能删）。

**删掉了什么（都是可证明的重复或坏文件）**

| 删除 | 理由 |
| --- | --- |
| 14 个 `candidate.bin` | 与 `models/b4c32-s*.bin` / `b2c16-s*.bin` 字节相同（md5 逐一核对） |
| `smoke4/models/gen_00X.bin`、`acon/gen_00X.bin`（重命名前的副本） | 同上，规范名已存在 |
| `srv1/models/gen_003…006.bin` | 与 `b4c32-s23240-d316000` 字节相同 |
| `runs/archive/docs_reports/`（16 MB） | 与 `docs/reports` + 模型重复，内容已全部合并 |
| `acon_server/artifacts.tgz` | 里面的每个文件都已在同目录解包 |
| `acon/a.bin b.bin c.bin init.bin`、`a_probe.py` | 一次性 A 条件化探针的权重，没有任何记录说明它们是什么；能力已由 `training/avalue.py` 覆盖 |
| `smoke2.log`、`runs/classic/`、`gens.json.bak` | 对应数据目录已不存在 / 空目录 / 备份文件 |
| `archive/b2c16-classic-20261122/models/gen_000.bin` | 与 `models/shuyi_resnet_v2.bin` 字节相同 |
| `runs/smoke/b2c16-20261122/models/*.bin`、`runs/smoke/…/probe.bin` | v2 + 37 平面，引擎按“退役布局”拒绝加载，留着只会在模型菜单里给出必然失败的选项 |

**留下的坑（明确记下来，不假装没有）**

- `archive/b2c16-classic-20261122` 里的 16×2 权重无法规范化命名：当时的 manifest
  不记录 steps/data。
- `training/b4c32-blocking-20261122/manifest.json` 少最后一代的记录（模型文件在，
  记录不在）；用 `--resume` 会重跑那一代。

## 2026-11-24 晚：自对弈分片与 checkpoint 已删

`gen_XXX/selfplay/shard_*.bin` 和 `gen_XXX/checkpoints/*.pt` 只为“训练中断后
`--resume`”存在，不是结果。转 b6c96 之后 b4c32 的分片再没有用处（不同架构不能
热启动，而用它当教师正是 b10c128 那轮失败的原因，见 `docs/reports/DIAGNOSIS_2026-11-22`），
所以本地和服务器上的都删了：

| | 之前 | 之后 |
|---|---:|---:|
| 本地 `runs/` | 1.4 GB | 21 MB |
| 服务器 `/root/shuyi_data` + `runs/blocking` | 598 MB | 0 |

留下的：`models/b*.bin`（每代最终模型）、`manifest.json`、`gen_XXX/arena/`、
`gen_XXX/logs/`、`gen_XXX/train_summary.json`、`train_metrics.csv`、`elo/`。
**这些就是全部结果**；要复现某一代的数据，用 manifest 里的配置重跑。

以后再有 run：跑完（或窗口结束）就删这两类目录，别攒着。

## 2026-11-24 晚：跨预算评测（runs/eval/）

一个预算一个目录，每对模型一个 JSON（`shuyi_selfplay_gpu --mode match` 的原样输出）
加一张 `results.csv`。`training/roundrobin.py` 产生它，`training/leaderboard_import.py`
把它加进 `runs/leaderboard/matches_<visits>.csv`（已数过的文件记在
`runs/leaderboard/imported_sources.json`，不会加两遍）。

| 目录 | 预算 | 模型 | 对局 | 用途 |
| --- | ---: | ---: | ---: | --- |
| `eval/ladder64` | 64 visits | 16 | 8000 | 每对 500 局，另加最弱档对随机 500 局 |
| `eval/ladder128` | 128 visits | 16 | 5120 | 每对 320 局（一小时窗口塞不下 500） |
| `eval/ladder256` | 256 visits | 15 | 600 | 每对 40 局，还差得远 |
| `eval/ladder512` | 512 visits | 15 | 420 | 每对 30 局 |

64/128 两张表现在是同一把尺子：**komi 0.5、16 档、最弱档对随机**。之前那两张全量循环赛
（各 2100 局）是 komi 1.26 打的，混进同一格就不是一次测量了，所以移到
`runs/leaderboard/legacy-sources/` 保存，不再参与计算。

**绝对分只在"离随机很远"的地方可信**：最弱档对随机的胜率从 93%（64 visits）涨到
96%（128 visits）时，ELO 从 +449 跳到 +564——这是 log 尺度接近饱和时的膨胀，不是它真
强了 100 分。**要比较预算，用同权重的直接对局**（`--visits-b`），不要拿两张表的绝对分
相减。

`probes/avalue/nopass-{v3,v4}-v64/` 是同一晚的 A 值标定原始输出（`komi_*.csv` 逐局
结果 + 每个点的 match JSON）：v3 模型不带 A 输入，量规则本身的先手优势；v4 模型带
A 输入，会自己补偿。结论在 `docs/RULES.zh-CN.md` §4.4。

**64 visits 那张表整张重建过**（一次性导入的旧格子自相矛盾，且与新的 2100 局冲突），
此后**只追加、不再重跑**：新对局加到格子上，来源文件由
`runs/leaderboard/imported_sources.json` 记账，重复导入不会加两遍。历史 arena JSON
导入出来的那批旧表**原样保留在 `runs/leaderboard/legacy/`**，不混进工作表——它们和
新数据的来源不同，混在一起也说不清哪一格是谁下的。

## 2026-11-29：服务器回收（那台机器随后被抹盘）

租的 3080（`root@223.109.239.36:10912`）用完要还，把除自对弈语料以外的全部结果取回来，
**按本文件的约定并进既有目录**，没有新建顶层目录：

| 取回的东西 | 落到哪里 |
| --- | --- |
| 模型权重（105 个文件 / 538 MB） | `training/<run>/models/`；其中 29 个是新文件，76 个按 sha256 判定与本地已有字节相同、直接跳过。teacher_ab 的四个臂归 `probes/teacher_ab/` |
| manifest、plan、日志、`gen_XXX/arena/`、`train_summary.json`、`train_metrics.csv` | `training/<run>/`（11 份 manifest、57 份 `match.json`、215 个 log） |
| 评测原始 JSON | `eval/{b10arms,b10windows,b6c96-nopass-20261127a-v256,b6c96-nopass-20261127a-v512,value64,ladder512,…}` |
| 排行榜 | `leaderboard/matches_{64,128,256,512}.csv`（与本地同内容，未覆盖） |

当时的合并脚本按 sha256 去重，同名但内容不同只报告不覆盖；该一次性脚本已随旧服务器清理删除。

**没取的（都能重建，所以不占地方）**：`gen_XXX/selfplay/shard_*.bin`（约 30 GB，参数和
种子在 manifest 里）、`gen_XXX/checkpoints/*.pt`（续训的优化器状态）、conda 环境、
`build/`、服务器上的 `src/` 副本（源码在 git）。**这回没有再攒分片和 checkpoint**，
符合 11-24 那条约定。

取回后 `runs/` 是 1788 个文件 / 623 MB，其中模型 90 个 / 488 MB。

### 这一批新进来的 run

| 目录 | 规则 | 时间 | 代 | 模型 | 结果 |
| --- | --- | --- | ---: | --- | --- |
| `training/b10c128-nopass-20261127a` | nopass | 11-27 17:43 → 11-28 03:0x | 5 | `b10c128-s358959…` … `s459519` | 每代 60 遍：−62，遍数过多 |
| `training/b10c128-nopass-20261128a` | nopass | 11-28 | 5 | `b10c128-s352603…` … `s402555` | 每代 2,332 局：+7/+21/−28/+35/+12，均值 +9 |
| `training/b10c128-nopass-20261128b` | nopass | 11-28 17:43 → 11-29 09:25 | 5 | `b10c128-s357811…` … `s449539` | 每代 4,285 局：+21/+44/+73/+35/+30，均值 +40.6，最好 `s403675` **+3051** |
| `training/b6c96-nopass-20261129a` | nopass | 11-29 13:06 → 22:08 | 6 | `b6c96-s356467…` … `s457407` | 每代 3,775 局：+28/+12/+30/+45/+54/+54，末代 **+3033**，终点 485 万局面 |
| `training/b10arms` | nopass | 11-28 | 1 代各一次 | `b10c128-{e8,e28,e60}-1s`、`s28`、`s28b` | 同分片不同遍数：+16/+29/−32 |
| `training/b10windows` | nopass | 11-29 | 1 | `b10c128-v512` | 512 visits 自对弈一代：−20（半份数据、无 replay，与 visits 混在一起，判不了 visits） |

`training/b10c128-grow`（扩宽的起点，字节等同 `training/b10c128-init/b10c128-s346359-d3675586.bin`）
和 `training/b10c128-plan` 也一并回来，是那一轮扩宽的输入和计划。

## 2026-12-16 整理记录

`training/` 一行未动；其余目录按“结论 / 原始数据 / 临时产物”重新归类：

- **结论迁到 `conclusions/`**：`FINDINGS.md`、`SYNC.md`、`data/score_witnesses.txt`，
  以及 `onnx_match/*/summary.md` 手写报告。`data/` 当时只剩两个测试模型夹具（后来迁到仓库根 `fixtures/`）。
- **删除的临时/过期目录**：`logs/`（旧运行日志）、`smoke/`（pipeline 冒烟）、
  `avalue/`（旧源码快照和 smoke）、`eval-stale/`（与 `eval/v512-20261201/` 重复）、
  `search_util/`（无元数据的一次性对局 CSV）、`diagnosis/`（旧服务器一次性脚本）。
- **合并进 `probes/` 的实验**：`a_balance/`、`cpuct/`、`utility/`、`eval-a1/` 和
  `diagnosis/teacher_ab/`；`FINDINGS.md` 里的路径引用同步更新。
- **ONNX 对照**：删除 `smoke/`、`smoke_cuda/`、被 genmove 修复作废的
  `tf2_vs_onnx_20261205/` 与 `..._after_genmove_fix/`，其余原始 JSON 留在
  `onnx_match/`，摘要移到 `conclusions/onnx_match/`。
- **评测目录**：去掉空目录、旧服务器一次性启动脚本、临时日志和匿名 A/B 测试
  （`fill64/`、`t_micro/`）；有来源/文档引用的原始对局结果保留。
- **排行榜**：删除 `.bak*` 和与当前表字节相同的 `legacy/matches_256.csv`；历史表与
  旧源数据保留。
- **NNUE**：相同模型副本只留一份，删除 smoke/随机测试/一次性分析脚本和过期中间产物；
  保留当前模型（`v6_s10`、`v5_s5`）、文档/工具引用的旧基线与对应检查点、当前训练语料
  （`gen024..027`）及被引用的 `gen020`/`gen022`/`teacher400k`。模型、检查点、语料、
  分片、对局分别归到 `models/`、`checkpoints/`、`corpora/`、`shards/`、`matches/`。
