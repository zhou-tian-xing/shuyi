#!/usr/bin/env python3
"""单线推：一条血脉上逐代的 Elo 增量直接累加，不做跨代锚定、不做全图拟合。

    python training/lineage_line.py                 # 默认跑 runs/training 里最新那条血脉
    python training/lineage_line.py --run PATH --out PATH

为什么不用全图拟合：拟合会把不同搜索形状、不同时代的对局放在同一张最小二乘里，
一条跨形状的边就能把整簇模型拉走几十到上百 Elo（2026-12-06：s825675 的 +3511 完全
由"它和 s671307 那一条边"钉住，而同一条血脉上的逐代累加是 +190，差 ~100）。
单线的代价是误差会累加（每步 ±25，六步合成约 ±61），但它不会凭空引入外来的位移，
而且每一步都能追到具体那份 arena 日志。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import math


def elo(score: float) -> float:
    if score <= 0 or score >= 1:
        return float("nan")
    return 400.0 * math.log10(score / (1.0 - score))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/training/tf2-b4c128nbt-nopass-20261204")
    parser.add_argument("--out", default="runs/leaderboard/lineage.md")
    args = parser.parse_args()

    run = Path(args.run)
    rows = []
    for line in (run / "generations.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    rows.sort(key=lambda r: int(r["gen"].split("_")[1]))

    total = 0.0
    out = [
        "# 单线血脉（逐代增量累加，不做全图拟合）",
        "",
        f"来源：`{run}/generations.jsonl`。每行是「这一代对自己的父代」的 400 局 512 visits 对局。",
        "",
        "| 代 | 模型 | 对父代 | 得分 | 本代 ELO | 累计 ELO | 断点 |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    prev_model = None
    for row in rows:
        parent = row.get("parent", "")
        score = row.get("score_a")
        gain = row.get("elo_gain")
        if gain is None and isinstance(score, (int, float)):
            gain = elo(float(score))
        gain = float(gain) if gain not in (None, "") else float("nan")
        if math.isnan(gain):
            out.append(f"| {row['gen']} | `{row['model']}` | `{parent}` | {score} | — | — | 无法计算 |")
            prev_model = row["model"]
            continue
        total += gain
        # 断点：父代不是上一代的模型，说明这条线在中间换过基线（比如从别的实验提拔）
        break_mark = ""
        if prev_model is not None and parent != prev_model:
            break_mark = "父代换了基线"
        out.append(
            f"| {row['gen']} | `{row['model']}` | `{parent}` | {score:.4f} | {gain:+.1f} | {total:+.1f} | {break_mark} |"
        )
        prev_model = row["model"]

    out += [
        "",
        f"**累计 {total:+.1f} ELO**（首行之前那一步的模型为基准 0）。",
        "",
        "读法：只看「本代 ELO」这一列的符号与大小；累计列会漂，因为每步都是 400 局、SE 2.5%（±25 ELO）。",
    ]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
