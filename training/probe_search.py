#!/usr/bin/env python3
"""同一个局面、同样的访问数，为什么 tf 的搜索看起来"又乱又浅"？

不是看截图猜，而是把引擎的 analysis 对象取回来数三个量：

  root 集中度   访问数最多的那一手占总访问数的比例。先验越平，这个数越小，
                5k 访问就摊到几十个候选上，每条线只有几十次访问——"深度不足"
                就是这个数字的直接后果。
  候选胜率跨度   头几手胜率的极差。跨度小于噪声（400 局的标准误约 2.5%）时，
                界面上的排序本身没有意义。
  等效候选数    exp(访问分布的熵)。它把"摊得有多开"压成一个数。

用法（同一个局面分别喂两个模型）：

    python training/probe_search.py --engine build-cuda/shuyi_engine.exe \
        --model runs/training/.../gen_008/models/tf2-...-s549279-d8858527.bin \
        --model runs/training/b6c96-nopass-20261126a/models/b6c96-s305983-d3226791.bin \
        --a 1 --visits 5000 --play "black e5 1" --play "red f5 1"
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "protocol" / "tests"))

from engine_client import EngineProcess  # noqa: E402


def final_info(engine, command):
    """跑一次 analyze，返回最后一个 info 对象（它带的访问数最大）。"""
    reply = engine.command(command)
    if not reply.ok:
        raise SystemExit(f"{command}: {reply.text}")
    last = None
    for line in reply.infos:
        if isinstance(line, dict):
            last = line
            continue
        try:
            last = json.loads(line)
        except json.JSONDecodeError:
            continue
    if last is None:
        raise SystemExit(f"{command}: no info line")
    return last


def describe(name, info):
    moves = info.get("moves") or []
    visits = [m.get("visits", 0) for m in moves]
    total = sum(visits) or 1
    share = sorted((v / total for v in visits), reverse=True)
    entropy = -sum(p * math.log(p) for p in share if p > 0)
    top = moves[0] if moves else {}
    top5 = [m.get("winrate", 0.0) for m in moves[:5]]
    spread = (max(top5) - min(top5)) if len(top5) > 1 else 0.0
    print(f"  {name}")
    print(f"    visits {info.get('visits')}  depth {info.get('depth')}  "
          f"pv {len(info.get('pv') or [])}  best {info.get('best')}")
    print(f"    winrate {info.get('winrate'):.3f}  score {info.get('score')}")
    print(f"    root moves with visits: {len(moves)}   >1%: {sum(1 for p in share if p > 0.01)}")
    print(f"    top-1 visit share {share[0]:.3f}   effective candidates {math.exp(entropy):.1f}")
    print(f"    top-5 winrate spread {spread:.3f}   "
          + " ".join(f"{m.get('move')}:{m.get('winrate', 0):.2f}/{m.get('visits')}"
                     for m in moves[:5]))
    print(f"    pv {' '.join((info.get('pv') or [])[:12])}")
    return {"top1_share": share[0], "effective": math.exp(entropy),
            "moves": len(moves), "depth": info.get("depth"), "pv": len(info.get("pv") or [])}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--a", type=float, default=1.0)
    parser.add_argument("--visits", type=int, default=5000)
    parser.add_argument("--play", action="append", default=[],
                        help='按顺序摆子，例如 "black e5 1"')
    parser.add_argument("--turn", default="red")
    parser.add_argument("--ruleset", default="",
                        help="classic / blocking / nopass；只在第一手之前生效")
    parser.add_argument("--engine-config", default="",
                        help="传给引擎的 --config（效用/权重在 shuyi.cfg 里，不是协议命令）")
    parser.add_argument("--score-search", action="store_true",
                        help="让 Q 用评分头的目差（score/10）而不是胜率——numerith_onnx "
                             "那条路线就是这么搜的，胜率只用来显示")
    args = parser.parse_args()

    engine_path = Path(args.engine).resolve()
    cwd = str(Path(__file__).resolve().parents[1])
    rows = []
    for model in args.model:
        engine_args = [f"--config={args.engine_config}"] if args.engine_config else []
        with EngineProcess(str(engine_path), cwd=cwd, args=engine_args) as engine:
            reply = engine.command(f"set_model {Path(model).resolve()}")
            if not reply.ok:
                print(f"{Path(model).name}: set_model refused: {reply.text}", file=sys.stderr)
                continue
            engine.command("set_backend cuda")
            if args.ruleset:
                engine.command(f"ruleset {args.ruleset}")
            engine.command(f"set_a {args.a}")
            if args.score_search:
                engine.command("set_score_search 1")
            engine.command(f"set_visits {args.visits}")
            for move in args.play:
                played = engine.command(f"play {move}")
                if not played.ok:
                    print(f"play {move} refused: {played.text}", file=sys.stderr)
            info = final_info(engine, f"analyze {args.turn} {args.visits}")
            print(f"\n{Path(model).name}")
            rows.append((Path(model).name, describe("", info)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
