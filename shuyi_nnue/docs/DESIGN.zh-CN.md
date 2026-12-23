# 数弈 NNUE 一期设计：模式码本 + 增量特征 + 深度优先搜索

版本：一期（2026-12-13）
代码：`shuyi_nnue/`；模型：`SHUYINUE` 二进制（`src/net.cpp` 是格式的唯一真源）。
实测数据都在本机（8 核 Ice Lake 笔记本，无 AVX-512 优化）上跑出，命令与输出见第 8 节。

---

## 1. 目标与非目标

一期要回答一个问题：**把"强网络"压成"每节点几十纳秒的评估"，再用 α-β 把省下来的算力
换成搜索深度，能不能在纯 CPU 上超过现在 MCTS-NN 的棋力？**

Rapfi 的五子棋论文（arXiv:2503.13178）证明了这条路在五子棋上成立：模式码本 + 增量更新 +
α-β，在**没有 GPU** 的机器上比 KataGo 系（Katagomo）强约 400 Elo。数弈与五子棋不同，但
"局部模式 + 增量"这一层的前提更强：数弈的**全部规则与计分都只读一个半径 1 的十字**
（`cell` + 四邻），线性棋形在这游戏里根本不存在。

一期的交付：

1. 本文件（结构设计与取舍）；
2. `shuyi_nnue/` 下可编译的 C++ 求值器 + 搜索器 + 测试；
3. Python 侧的训练/导出/对拍代码；
4. 一份带实测数字的训练计划（`PLAN_TRAINING.zh-CN.md`）。

一期**不做**：迭代自对弈的完整闭环、分布内验证的 Elo 表、多线程搜索、int8 量化。
这些在计划里都给了预算与验收口径。

---

## 2. 为什么是"十字码本"，而不是"棋形码本"

五子棋的战术单元是**长度 11 的直线**（Rapfi 取 ±5），因为连五只沿四个方向成立。数弈没有
连线胜负：

* 计分：`f(c) = sgn(maxR(c) - maxB(c))`，`maxR/maxB` 取 `c` 与其四邻（曼哈顿距离 ≤ 1）；
* 落子限制（blocking/nopass）：`n` 只能落在"四邻敌子最大数字 < n"的空格；
* 终局：54 手落完，或（nopass）轮到的一方无处可落。

三件事读的是**同一个十字**。于是：

* 两枚棋子只要不共处某个十字，就永远不影响对方的格子分——交互范围恰好是 2
  （两枚相隔 2 的棋子会同时出现在中间格的十字里）；
* 一个格子的全部规则相关信息 = 它的十字 5 格。

这正是码本的适用条件。码本取 `cross(c) = (自身, 上, 下, 左, 右)`，每格一个 20 状态编码
（空 / 红 1..9 / 黑 1..9 / 界外），四臂**排序后**作为多重集存储。排序不是偷懒，是正确
的：棋盘的正方形对称群（8 个）只置换四臂，计分与落子限制都不变，所以两个只差臂顺序的
十字**在数学上等价**，给它们不同的权重只会浪费参数与数据。

| | 五子棋（Rapfi MixNet） | 数弈（本设计） |
|---|---|---|
| 局部模式 | 4 方向 × 11 格直线 | 5 格十字 |
| 状态数 | 3（空/黑/白） | 20（空 / 红 1–9 / 黑 1–9 / 界外） |
| 码本行数 | 397,488（3^11 裁剪后） | **177,100** = 20 × C(23,4) |
| 码本宽度 | 32 / 64 / 128 | 32（一期） |
| 增量更新 | 4 × 11 个方向特征 | **≤ 5 格**（`crossCells`） |
| 输出 | 策略 (H×W) + 胜/负/和 | 分数（P+A，点数）+ 胜率 + 729 策略 |

注意数弈的码本**比五子棋小**：20 状态看起来更大，但只有 5 格且四臂可排序，行数只是
Rapfi 的 45%。这是本设计最大的运气。

---

## 3. 特征与增量更新

### 3.1 索引

```
slot(empty)=0, slot(red n)=n, slot(black n)=9+n, slot(off-board)=19
arms = [north, south, west, east] 的 slot 值，升序排序
rank = Σ_{k=0..3} C(arms[k]+k, k+1)            // 组合数系统，重复组合
index = slot(centre) * 8855 + rank              // [0, 177100)
```

`C(arms[k]+k, k+1)` 用 24×5 的 constexpr 表。`tests/test_pattern.cpp` 验证了三件事：
索引在范围内、8 个对称不变、20^5 个槽赋值恰好覆盖 177,100 个索引（单射）。

### 3.2 累加器

对每个格子 `c` 取码本行 `E[c] ∈ Z^32`（int16，单位 1/32）。搜索同时维护两个**可加**的池化量：

```
sum      = Σ_{c=0..80} E[c]                      (32 维，int32)
group[g] = Σ_{c ∈ 3×3 区域 g} E[c]               (9×32，int32)
```

落子/悔棋只改变 `c` 及其四邻的十字（`pattern::crossCells`），所以一次更新是：

* ≤ 5 次码本查表；
* ≤ 5 × 32 次 int32 加/减（新旧行做差）。

**全是整数，因此 play/undo 精确可逆**——浮点累加器会因为加法顺序漂移，使搜索结果依赖着法
顺序，这类 bug 很难查。`tests/test_features.cpp` 在校验这一点：任意 play/undo 序列之后，
增量状态必须与"从头重建"逐字节相等（每走一步都查）。

代价：每节点 ~2 × 5 × 32 = 320 次 int16 读写（因为子节点返回后要再刷新一次）。相对 24k
MAC 的价值头，这项几乎免费。

### 3.3 为什么不做 depthwise 3×3 卷积

Rapfi 在池化前加了一层 depthwise 3×3，把感受野从 11 格扩到 13 格。数弈不需要：半径 2 的
交互已经被"两枚棋子共享一个中间十字"捕获了（第 2 节）。加卷积的代价是**改变一个棋子会
影响 13 个格子的卷积输出**，增量更新从 5 格变 13 格 × 9 tap，收益不确定、复杂度确定。
一期先不做，留作二期 A/B。

---

## 4. 网络结构

```
features   E[c] = codebook[crossIndex(c)]                   int16 × 32 / 格
pooling    mean(E) 与 9 个 3×3 区域 mean(E)                  (10 × 32 = 320)
globals    24 维（双方手牌 18、行棋方、手数、空格、P、A、|A|）
value      [320+24] → 64 ReLU → 32 ReLU → {score, win}
policy     cell:   dot(E[c], w_cell)                        (81 个标量)
           number: dot(E[c], w_n) + b_n + g·w_gn            (9 个 logit / 格)
```

* **价值头输出"终局总分"（P + A），单位点**。这是这游戏里 α-β 真正最大化的量：没有将杀，
  终局分是整数 + A，赢就是正的分数。另有一个胜率输出（MCTS 与显示用）。
* **策略头分两级**：cell 标量用于"短名单"（选哪些格子进入搜索），number logit 用于格内
  数字排序。这是把 729 分支压到可用规模的关键，见第 5 节。
  cell 标量的定义（二期修正后）：
  `cell(c) = dot(E[c], cellW + modW·tanh(modH·ctx)) + cellB + cellPos[c] + regionW·mean(E[region(c)])`，
  `number(c,n) = dot(E[c], numW[n]) + numB[n] + numPos[c][n] + ctx·numCtx[n] + cell(c)`。
  这四项位置/全局项不是装饰：**没有它们，策略头连 256 个局面都拟合不了**（见 4.2）。
* 参数量：码本 177,100 × 32 = 5.67M，价值头 22k + 2k，策略头 ~600。总计 **5.7M**，
  文件 **11.1 MiB**（int16 码本 + float32 头）。

### 4.2 为什么策略头必须有位置/全局项（二期的实测）

码本特征是**平移不变**的：两个十字相同的格子得到同一个 logit。对价值（全场求和的一个数）
没问题，对策略是致命的——搜索给两个同形格子的概率可以差 15 倍。

过度拟合测试（256 个局面、400 步、同一份代码）：

| 策略头 | loss | top1 |
|---|---:|---:|
| 只有局部十字 | 3.65 | 36% |
| 加位置/区域/全局调制 | 2.36 | 82% |
| （目标分布自身熵） | 1.63 | — |

在 1.57M 真实局面上，这也只把 top1 从 6% 提到 10%：**半径 1 的十字对计分完备，对策略不够**。
下一步是把半径扩到 4 的线特征（见 `PLAN_TRAINING.zh-CN.md` §7.5）。

### 4.1 与 Rapfi 的取舍对照

| Rapfi | 本设计 | 理由 |
|---|---|---|
| 映射网络训练后烘成码本 | 直接把码本当 embedding 表训练 | 行数只有 177k；Rapfi 的映射网络是为了让 397k 行共享梯度，我们的数据量/行数比更宽松 |
| 策略头 dynamic conv（全局调制的 1×1） | cell 标量 + number logit 两级 | 729 个动作里，全局调制的作用被"先选格再选数字"分解掉了，还省掉 81×C×P 的卷积 |
| value grouping 3×3 + star block | 3×3 分组池化，普通 MLP | star block 在 α-β 下被论文自己测出"去掉更快更准"（Tab.3），一期不引入 |
| int16/int8 混合量化 + AVX2 | int16 码本 + float32 头 + AVX2/FMA | 头只占 24k MAC；先把结构跑通，int8 量化留到二期（预计头快 1.5–2×） |

---

## 5. 搜索

`src/search.cpp`。分支因子 729，所以搜索的形状必须由网络决定：

1. **单元短名单**：每节点算 81 个 cell 标量（预计算好的每码本行标量，81 次查表），取前
   `cellsBase + cellsPerDepth × (depth-1)` 个（PV 节点 ×1.5，上限 40）；每格算 9 个 number
   logit 并排序；按"名次轮转"（rank-major round-robin）发出——先所有格子的第一志愿，再所有
   格子的第二志愿……如果按格子顺序发，宽度 24 就只能看到 3 个格子，等于丢掉广度。
2. **着法上限**：`movesBase + movesPerDepth × (depth-1)`（PV ×1.5，上限 96）；配合 LMR
   （i≥3 起减，最多减到 depth-2）与 futility/LMP。
3. **置换表**：4 项/64B 缓存行，32 位校验 tag，按 depth−age 替换；分数是点数（半分为单位），
   没有将杀分数，所以**没有 ply 修正**——这消掉了一整类 TT bug。
4. **终局精确区**：剩 ≤ `exactPlies`(4) 手时**关掉全部启发式**（宽度、LMR、futility），
   剩下子树就是精确的。测试 `searchExactZoneIsExact` 用 plain minimax 对拍。
5. **强制过手**：blocking 下无子可落时 `searchMoves` 发出 `pass`，搜索把它当一手走
   （`test_search` 会扫出这种局面并验证返回 `pass`）。
6. **迭代加深 + 根排序**：根节点每层按上一层分数重排；节点计数/墙钟限流，未完成的一层整体
   丢弃。

`SearchLimits::pruning = false` 时以上 1/2/4 全部关闭，搜索退化为"深度受限 minimax +
NNUE 叶评估"，`tests/test_search.cpp` 用它做正确性对拍（深度 2/3，终局与中局各一组）。

---

## 6. 数据流与文件格式

```
Python (torch)  ──train_distill.py──▶  student.bin (SHUYINUE)
                                            │
                        nnue_move / Searcher ┘   src/net.cpp 只认这一个格式
```

`SHUYINUE` 头 64 字节：magic、**version=2 或 3**、channels、codebookSize、groups、hidden1/2、
globals、flags（bit0 胜率头，bit8-15 调制宽度，bit16-23 每格标识查询宽度）、
featureScale(32)、policyScale(32768)。
随后是 int16 码本、int16 的 cell/num/mod 权重、float32 的位置/区域/全局调制表与价值头。

**v3** 在文件末尾追加两张表，用于"每格标识查询"（见 `DIAGNOSIS.zh-CN.md`）：

```
i16 cellId[81 * W]          # 每格的查询向量，scale 1024
f32 cellKey[W * valueInput] # 把 ctx 投到 W 维的键
cell(c) += <cellId[c], cellKey * ctx> / 1024
```

v3 只比 v2 多 81×W 个 int16 与 W×344 个 float32（W=32 时约 50 KB），前向多 81×W 次乘加。
C++ 读入时校验版本、宽度、码本大小、调制宽度与 cell-id 宽度，不匹配直接拒绝（不会"猜"着用）。

**对拍**：`python/tests/test_parity.py`（CTest 里叫 `shuyi_nnue_python`）用 Python 生成随机
模型 → C++ 加载 → 6 局随机对局里取 18 个局面，比较 81 个模式索引、32 维特征和、24 维全局量、
value score/win、81 个 cell logit、729 个 number logit；v2 与 v3 各跑一遍。两边实现一旦漂移，
这个测试立刻红。

---

## 7. 实测（本机）

环境：`Intel64 Family 6 Model 126`（Ice Lake，8 核笔记本），MinGW g++ 14.2，`-O3`，
AVX2+FMA 运行时分派，单线程搜索，64 MB TT。

| 项目 | 实测 |
|---|---|
| 搜索吞吐（depth 5，72 个局面，随机权重一次冷机） | 444k nodes/s |
| 搜索吞吐（depth 5，训练后模型三次） | **266 / 390 / 436k nodes/s**（中位 390k） |
| 搜索吞吐（depth 8，单局面） | 425k nodes/s |
| 纯价值头（随机 / 训练后 / v2 头） | 826k / 601–755k / 483–705k eval/s |
| 搜索吞吐（depth 5，**v2 头**，真实语料训练） | **301 / 313k nodes/s** |
| 每节点成本 | ≈ 2.3–3.8 µs（含策略排序、TT、增量特征） |
| 有效分支因子（随机网络 = 最差排序） | 2.7–3.8（depth 4–7） |

这台笔记本的单核频率在 1.5–3.5 GHz 之间浮动，同一份二进制同一组局面的吞吐能差 1.6 倍，
所以上表给区间而不是一个数。**最慢的一次 266k 仍是 150k 目标的 1.8 倍**。

随机权重的 444k 与 425k 是"排序最差"的情形（策略是噪声 → 剪枝最弱、节点最多），可以当作
吞吐下限与有效分支因子的最差情形来读；训练后模型在同样深度上节点更少（depth 6：167k vs
697k），单位时间吞吐则受频率影响落在同一区间。

评估成本的构成（估算）：价值头 24k MAC ≈ 1.2 µs，cell/number 策略 ≈ 0.3 µs，TT/特征/movegen
≈ 0.4 µs，其余为重复评估与缓存未命中。二期最值得做的三件事：
(1) 价值头改 int16 GEMM（预计 1.5–2×）；
(2) 把 `sum/group` 的 int32→float 转换向量化；
(3) 子节点返回后的特征刷新改成"存旧行、拷回"。

---

## 8. 复现命令

```bat
cmake -S shuyi_nnue -B build/shuyi_nnue -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/shuyi_nnue -j 8
build\shuyi_nnue\shuyi_nnue_tests.exe            :: 全部测试
ctest --test-dir build/shuyi_nnue --output-on-failure

build\shuyi_nnue\nnue_bench.exe --random-net --depth 5 --games 6
build\shuyi_nnue\nnue_move.exe --model w.bin --moves "e5-5 c4-3" --depth 8 --pv
```

训练侧：

```bat
python shuyi_nnue\python\tools\distill_data.py --teacher <teacher.bin> --games 400 --out corpus.npz
python shuyi_nnue\python\tools\train_distill.py --data corpus.npz --out student.bin --epochs 12
```

---

## 9. 已验证 / 未验证

已验证（自动化）：

* 搜索板与参考规则逐手对齐（三个规则集、随机对局、着法集合、分数、Zobrist、终局、过手）；
* 增量特征 == 全量重建（每步、每次悔棋）；
* 关闭剪枝时搜索 == plain minimax（终局深度 3、中局深度 2）；
* 终局精确区 == plain minimax；
* 搜索不改变调用方的棋盘；同参数两次搜索逐位相同；
* 模型存/读往返一致；坏文件被拒；
* Python ↔ C++ 前向对拍（含索引、特征和、全部 logit）。

未验证（二期第一批）：

* 真·训练后的强度：一期只验证了管线与"能学"（见训练计划 T0）；
* 时间控制下的稳定性（当前只有节点数/墙钟，未做时间分配策略）；
* blocking 规则下的完整对局质量；
* 多线程（当前单线程，`Searcher` 非线程安全是刻意的）。

---

## 10. 风险与对策

| 风险 | 观察 | 对策 |
|---|---|---|
| 码本 5.7M 参数在小数据上过拟合 | 训练/验证 policy top1 差距拉大 | 码本 weight decay、dropout 行、或退回 Rapfi 式映射网络（共享梯度） |
| 分组池化丢掉远距离战术 | 价值头学不会"两端同时受攻" | 加 depthwise 3×3（第 3.3 节，增量代价可控）或把 9 组池化改成"行/列/对角"三套 |
| 宽度限制让引擎看不到关键着 | 与 MCTS 引擎对局中出现"明显漏着" | 提高 rootCells/短名单上限；或对根节点做一遍 VCF 式战术扫描（二期） |
| 分数与胜率目标不一致 | 搜索偏好"赢很多"而非"赢" | 目标就是终局分（这游戏终局分即胜负的充分统计量）；显示时再经 sigmoid 转胜率 |
| int16 码本饱和 | 训练时码本值超出 ±900 | 导出时裁剪并告警；训练时对码本做 clamp 正则 |

---

## 11. 2026-12-23 修订：可训练的全局调制与 v7 价值选项

* 第 4 节的 `cellW + modW·tanh(modH·ctx)` 在旧空间模型里是死分支：
  `mod_h.weight` 与 `mod_w` 两侧都初始化为 0，导数互含对方因子，检查点里也全 0。
  现在两侧用标准差 0.02 的小随机初值；存量的 S5/S10 文件不改写。发现和证据见
  `DIAGNOSIS.zh-CN.md` 的 2026-12-23 节。
* 训练新增 `--value-film none|shared`（`ShuyiNnue(value_film=...)`）和
  `--value-pool K`（`value_pool=K`）。`none` 只让价值特征图绕过策略所用的全局
  逐通道缩放/偏移，24 个全场数字仍是价值 MLP 的输入；不是旧的 `value_no_hands`。
  `K>0` 时价值头输入为 `376 + 32K`：每组一个 32 维查询，对 81 格特征做点积、沿格
  softmax、再按权重平均，追加到原输入之后。缺省仍是 `shared`、`K=0`。
* 启用新选项的空间模型导出为 **SHUYINUE v7**：第 48 字仍为价值输入宽度
  （376+32K），第 52 字为块数，第 56 字打包 `policyFilm | valueFilm<<8 | poolCount<<16`
  （film 0=无、2=块后；v7 要求策略 film=2），第 60 字为策略输入宽度 376。K>0 时文件
  末尾追加 K×32 个 float32 查询权重。v5/v6 的布局与读取结果不变；新引擎读旧文件正常，
  旧引擎不认识 v7 版本号会明确拒绝。
* C++ 的 `Net::syncTrunk` 在价值不用 film 且只做叶子估值（`needPolicy=false`）时
  连策略 film 的点积也跳过；内容加权平均只读当前 `vfeat_`，不新增持久累加器。
  `initRandomTrunk` 和 C++ 单测覆盖 shared/none × pool 0/4 的往返、叶子一致和增量
  落子/撤销；Python/C++ 前向对拍见 `check_trunk.py` 与 2026-12-23 诊断记录。
* 首轮筛选只跑了 1 个 epoch：修复调制本身没测出棋力收益；`value-film none` 价值相关
  多为小升但未过预定门槛；`value-pool 4` 在留出自对弈上变好，在固定门限局面上没变好
  且纯估值慢约 1.8–2.2 倍。因此两者都保持默认关闭，结果和限制见诊断文档。
