# 产物同步

从 `223.109.239.36` 拉到本机：2026-12-09 21:52:58

共 256 个文件，582.5 MB。目录位置和服务器上的路径一一对应。

快照时 `gen_*/ab_*/` 还在收尾；那几个 `-e96-` / `-lr5e5-` / `-s512-` 的 `.bin` 是训练启动时先落的一份初始权重（`--out` 在开跑时就写），跑完会被覆盖；判它们要看同一目录下的 `arena_vs_base.json`。这份清单只对应 2026-12-09 的快照。

## 模型文件

| 文件 | 大小 | sha256 |
| --- | ---: | --- |
| `runs/training/tf2-b12c336nbt2-nopass-20261208/gen_000/models/tf2-b12c336nbt2-s1020939-d17061475.bin` | 33.4 MB | `8d307313e7cf3c6cbc1786cebc11ccdad00857cce9495853eb9e497f13d5e663` |
| `runs/training/tf2-b12c336nbt2-nopass-20261208/gen_000/models/tf2-b12c336nbt2-s948914-d16213665.bin` | 33.4 MB | `85591138330e42d7a5cacd12947b05960ed43d06d82e2fce72e38df3c29790c7` |
| `runs/training/tf2-b12c336nbt2-nopass-20261208/gen_000/models/tf2-b12c336nbt2-s983163-d16213665.bin` | 33.4 MB | `1fee76459d37f979eaf8ab6c52aaf72dad7587116f9e53bd66ab9f77a9dff360` |
| `runs/training/tf2-b12c336nbt2-nopass-20261208/gen_001/models/tf2-b12c336nbt2-s1027243-d17273319.bin` | 33.4 MB | `44b587b2d0a41c2208b1482680f43fea9069bd11f7cb744848fd39113ecc222b` |
| `runs/training/tf2-b12c336nbt2-nopass-20261208/gen_001/models/tf2-b12c336nbt2-s1030395-d17273319.bin` | 33.4 MB | `c4369dab2a2d8ca8f9296bf23bf9352ef8b1d7a1a2111d2c25896c34472cd9ea` |
| `runs/training/tf2-b12c336nbt2-nopass-20261208/gen_002/models/tf2-b12c336nbt2-s1033547-d17485355.bin` | 33.4 MB | `973979c709922d7d07d71eda254d52e2f874ccea052ae4ff5c2bfa1aa96ae2eb` |
| `runs/training/tf2-b12c336nbt2-nopass-20261208/gen_003/models/tf2-b12c336nbt2-s1039851-d17697474.bin` | 33.4 MB | `9b7eebfd629bec511b73a6c3d6869add5d9bcc37961cb64a1de2b5616ea30c08` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/arm128/models/tf2-b4c128nbt-arm128e16-s765819-d13191694.bin` | 10.8 MB | `ac36d9249aabb64d388a64355683a54ae27290216700bf236e3005701484ba57` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/arm128/models/tf2-b4c128nbt-arm128e32-s784715-d13191694.bin` | 10.8 MB | `bc6bff8bfa829f154f967e5808fb50acbaba5f5eabf37cb1e788887581576601` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/arm_winloss/models/tf2-b4c128nbt-wl-s876043-d14728803.bin` | 10.8 MB | `f2672da70f49e770c6c8733e7748d58621b939b7a820bc58210a97f0ce39f0e9` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/control_v5/candidate.bin` | 11.1 MB | `688bbade543d48625474540f67b421a6b10217701a995ed17343ce468a467d40` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_009/models/candidate.bin` | 10.8 MB | `1bdfeab99e5c3b7b16f2a2fc53f9594e6d279917bda127f11e83d980514dc869` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_009/models/control-v5-s550851-d9070198.bin` | 11.1 MB | `688bbade543d48625474540f67b421a6b10217701a995ed17343ce468a467d40` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_009/models/tf2-b4c128nbt-s550851-d9070198.bin` | 10.8 MB | `1bdfeab99e5c3b7b16f2a2fc53f9594e6d279917bda127f11e83d980514dc869` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_010/models/tf2-b4c128nbt-s552427-d9282430.bin` | 10.8 MB | `eec4098638e5e92c81045471df815b355350a223c55da7e880fe2063f156dcb2` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_011/models/tf2-b4c128nbt-s555399-d9682450.bin` | 10.8 MB | `e33805caf5633512b02b82b2a7e592b738b6c4214bf2350dc342ca38aa09d7f3` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_011/models/tf2-b4c128nbt-s576203-d9682450.bin` | 10.8 MB | `3f6bb631176f304fc76fcfbeb6623856f0375cc5ed6b3aeb86d9d39ea2f379f1` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_013/models/tf2-b4c128nbt-s599979-d10082471.bin` | 10.8 MB | `85f40249252a6f63c3719fd50535b51094cf80f2fcba2080d9fded826f07393f` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_014/models/tf2-b4c128nbt-s623755-d10482516.bin` | 10.8 MB | `0404d215d01072c4cf6f310748b81295a81a21a53b76ac3f2afbaa6933e8d482` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_015/models/tf2-b4c128nbt-s647531-d10882563.bin` | 10.8 MB | `2260a1615cbde515302f7a084d9985a08a91f54d91a3f461c890e82c0e753dd5` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_016/models/tf2-b4c128nbt-e96-s718859-d11282604.bin` | 10.8 MB | `662951591f4583bf0d90f5499a9ee70b351c58cf200db5c5d977d46e27c0ccc6` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_016/models/tf2-b4c128nbt-lr5e5-s671307-d11282604.bin` | 10.8 MB | `0b327d1a8cc5ab0f17ab097bc09c1a0ab6ae300cf881e68fdcfec3cd08e59d7b` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_016/models/tf2-b4c128nbt-newsearch-s671307-d11282604.bin` | 10.8 MB | `d173ec1c051ef35426dec53fce424fcd5057e3e7bd817657266614440655d575` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_016/models/tf2-b4c128nbt-s128-s671307-d11282604.bin` | 10.8 MB | `7963ac67842c21db571f077fa8830db5978e3980e5b4cc0eae5cfedcb1de4bd7` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_016/models/tf2-b4c128nbt-s512-s671307-d11282604.bin` | 10.8 MB | `8862f0c764a4327ed3a1c0436e21975aa0e4a7524692d68193598bcba7cbdcfe` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_016/models/tf2-b4c128nbt-s671307-d11282604.bin` | 10.8 MB | `1bd0875b468316659e7efb6d13412f9d51c3bbe1e9b9908caae9a48ae1ff9a1c` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_017/models/tf2-b4c128nbt-s696491-d11706593.bin` | 10.8 MB | `13fdcb7cf153a4d86f8c2017794bcaebce9a1fc43fc7bc418f31046de72836a0` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_018/models/tf2-b4c128nbt-s721707-d12131068.bin` | 10.8 MB | `a5842b321a9d693196fa25f575b2787795acba0380afec92fac2b0f346f46c9c` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_019/models/tf2-b4c128nbt-s746923-d12555489.bin` | 10.8 MB | `1111a2ef762c74a23fcc8c6420c65e06b05921e19c8cfd0235fdee5aeca321b6` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_020/models/tf2-b4c128nbt-s800459-d13456780.bin` | 10.8 MB | `fa89aa6e3f5cf54cf5e30d21aa14cb87fef0d2a1d3baaae298eae3fecb5300d3` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_020_base/models/tf2-b4c128nbt-s784715-d13191694.bin` | 10.8 MB | `bc6bff8bfa829f154f967e5808fb50acbaba5f5eabf37cb1e788887581576601` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_021/models/tf2-b4c128nbt-s825675-d13881003.bin` | 10.8 MB | `d6a5f5b4ae25dd003835e47fbd3fd37548521e9280a0dbbb6fe0becb95884fef` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_022/models/tf2-b4c128nbt-s850859-d14305071.bin` | 10.8 MB | `d621c4d8eb8565a75bcb8b7b025a6a1fa9a8d8598fe1a9b5b190e9b1a531666c` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_023/models/tf2-b4c128nbt-s876043-d14729109.bin` | 10.8 MB | `f22b103528ed987805b6deab5b248d83ff7f99fdd3e8149d25057dbb2d6b7a44` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_024/models/tf2-b4c128nbt-s901259-d15153469.bin` | 10.8 MB | `7489645be7757c093d3441480267c1b13aabeaabdce4ae243591f97c5d4b2225` |
| `runs/training/tf2-b4c128nbt-nopass-20261204/gen_025/models/tf2-b4c128nbt-s926475-d15577601.bin` | 10.8 MB | `ba8902d4e20658938a03a605e1c39d10de8b46d98f455964c110804f3c76b677` |

## 没拉的

| 东西 | 服务器上的大小 | 为什么不拉 |
| --- | ---: | --- |
| 每代 `selfplay/shard_000.bin` 与 `runs/{bootstrap,gen1,gen2}` | 合计约 10 GB | **不拉**。2026-12-07 用户判定语料完全没用（复现靠配方和种子，不靠存原始数据），脚本里已去掉这个选项 |
| 其余代的 `candidate_last.pt*` | 各约 66 MB | torch 检查点，只有续训用；gen_016 的那份已单独拉回 |
| `runs/bootstrap`、`runs/gen1`、`runs/gen2` | 146 + 68 + 135 MB | v5 引导阶段的自对弈语料，同一类原始数据 |
| `gen_016/ab_*` | 66 MB 起 | 三档实验还在写，跑完再拉 |
