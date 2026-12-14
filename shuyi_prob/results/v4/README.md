# V4 实测棋谱

这些 JSONL 是 2026-12-14 在本机（Windows，MinGW GCC 14.2，`-O3`，单线程）跑出的
完整对局记录。每行一局，包含：

```json
{"round":0,"game":0,"red":"v4","black":"policy",
 "opening":["g2:6","c5:9","i3:1","i5:4"],
 "moves":["g2:6","c5:9","i3:1","i5:4","b2:9", "..."],
 "score":-4.0,"winner":"black","stones":54,"remaining":0,"early":false,
 "first_red_9":5,"first_black_9":2}
```

`score` 是红方视角的规则分 `raw + A`（`A=1.0`）；`first_red_9` / `first_black_9`
是 1 基手数，`-1` 表示该方没有使用 9。`red` / `black` 是玩家名。

## 主对局

| 文件 | 对局 | 设置 |
| --- | --- | --- |
| `b4c32_300ms_seed20261219.jsonl` | V4 vs b4c32 policy，20 局 | 300 ms，4 手开局 |
| `b4c32_300ms_seed20261220.jsonl` | V4 vs b4c32 policy，20 局 | 300 ms，4 手开局 |
| `v0_300ms_seed20261215.jsonl` | V4 vs V0，10 局 | 300 ms，4 手开局 |
| `v0_300ms_seed20261216.jsonl` | V4 vs V0，20 局 | 300 ms，4 手开局 |
| `b6c96_300ms_v4.jsonl` | V4 vs b6c96 policy，10 局 | 300 ms，4 手开局 |
| `b6c96_300ms_v4e.jsonl` | V4-E vs b6c96 policy，10 局 | 300 ms，4 手开局 |
| `v4e_300ms_seed20261217.jsonl` | V4-E vs V0，10 局 | 300 ms，4 手开局 |
| `v4_v4e_300ms_seed20261221.jsonl` | V4 vs V4-E，10 局 | 300 ms，4 手开局 |

## 参数扫描

`gamma_scan/`：5 个 gamma × 4 种开局（0/2/4/6 手），每种 6 局，20 ms/步，
初筛种子 `22000+opening`。

`gamma_valid/`：gamma 3/6/9 × 4 种开局，每种 6 局，20 ms/步，独立验证种子
`33000+opening`。

`fixed_evals/`：gamma 6/9 × 4 种开局，每种 6 局，`--max-evals 3000
--exact-pieces 0 --time-ms 0`，种子 `55000+opening`。

`v4_v4e/`：V4 vs V4-E × 4 种开局，每种 6 局，20 ms/步，种子 `44000+opening`。

`v4e_v0/`：V4-E vs V0 × 4 种开局，每种 6 局，20 ms/步，种子 `44000+opening`。

文件名中的 `o0/o2/o4/o6` 是 `--opening-plies`。

## 复现命令

```bash
# V4 vs b4c32
./build/shuyi_prob/prob_match \
  --model "runs/training/b4c32-blocking-20261123/models/b4c32-s42012-d595499.bin" \
  --red v4 --black policy --games 20 --time-ms 300 --opening-plies 4 \
  --seed 20261219 --out build/shuyi_prob/v4_b4c32.jsonl

# gamma 扫描的一组
for o in 0 2 4 6; do
  ./build/shuyi_prob/prob_match --red probability --black v0 --gamma 6 \
    --games 6 --time-ms 20 --opening-plies "$o" --seed $((22000+o)) \
    --out "build/shuyi_prob/scan_g6_o${o}.jsonl"
done

# 固定估值预算
for o in 0 2 4 6; do
  ./build/shuyi_prob/prob_match --red probability --black v0 --gamma 6 \
    --games 6 --time-ms 0 --max-evals 3000 --exact-pieces 0 \
    --opening-plies "$o" --seed $((55000+o)) \
    --out "build/shuyi_prob/fixed_g6_o${o}.jsonl"
done
```

`prob_match` 会自动把奇数局数补成偶数；`--games 6` 是 3 轮、每轮交换红黑。
