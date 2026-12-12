#!/usr/bin/env python3
"""两个引擎进程对下：同一模型、同一预算，只让两份 shuyi.cfg 不同。

用途是回答一类问题，而且只有一个答案算数：**哪套配置更强**。
`training/probe_search.py` 能看访问集中度，但集中不等于对——一个自信而错误的
价值同样能让访问集中。这里让两边真下，胜负才是证据。

    python training/engine_match.py \
        --model runs/.../gen_008.bin \
        --config-a cfg/mixed.cfg --config-b cfg/score.cfg \
        --games 400 --visits 512 --a 1 --ruleset nopass

两边各起一个 `shuyi_engine`，每步把同一个着法同时 `play` 给两方（两边的树都
跟到同一局面），然后让轮到的一方 `genmove`。先手交替，所以颜色偏差在配对里抵消。

配置差异只在启动参数里：`search.utility` 之类是引擎启动时读的，不是协议命令，
所以这里必然是两个进程，不能是一个进程里换开关。
一个 512 visits 的搜索在 CPU 上要上百秒，所以这个工具实际要在有 CUDA 后端的机器
上跑；本地 CPU 只够把流程走通。

**必须带 `--vary-seed`。** 引擎的搜索是确定性的：同一个 seed、同一个局面，选点
完全一样，而 seed 只从配置读。不带它的话 `--games 400` 是把同一局重放 400 遍
（先手各一条），算出来的 Elo 只有一个样本。2026-12-04 的 400 局 `mixed vs
winloss` 就是这么来的（200:0:200、平均目差正好 1.0），不是测量结果。修好之后
同一条命令逐局换 seed、逐局重开进程，`distinct_games` 会在结果行里报出来。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "protocol" / "tests"))

from engine_client import EngineProcess  # noqa: E402

MAX_PLIES = 54          # 2 sides x 9 numbers x 3 pieces


def parse_move(text: str):
    """"a2 6" -> ("a2", 6); "pass" -> ("pass", 0)."""
    parts = text.split()
    if not parts:
        return None
    if parts[0] == "pass":
        return ("pass", 0)
    if len(parts) != 2:
        return None
    return (parts[0], int(parts[1]))


def last_info(reply):
    info = None
    for line in reply.infos:
        if isinstance(line, dict):
            info = line
    return info


def final_margin(engine, side: str, timeout: float = 600.0) -> float:
    """终局分数（红方视角，含 A）。

    协议里的 `score` 是"轮到谁谁视角"的期望终局分，终局局面下它是精确值。
    """
    info = last_info(engine.command(f"analyze {side} 1", timeout=timeout))
    if info is None:
        raise SystemExit("no analysis at the end of the game")
    score = float(info.get("score", 0.0))
    if not info.get("has_score", False):
        raise SystemExit("no score at the end of the game")
    return score if side == "red" else -score


def play_game(red: EngineProcess, black: EngineProcess, red_name: str, args) -> dict:
    """下一整局，返回 {winner, margin, plies}。"""
    sides = {"red": (red, black), "black": (black, red)}
    for engine in (red, black):
        # `ruleset` drops the model and the engine on purpose (they belong to the
        # old rule set), so it is set once at startup and only the position is
        # reset here.
        engine.command("clear_board")
        engine.command(f"set_a {args.a}")
        engine.command(f"set_visits {args.visits}")
    turn = "red"
    passes = 0
    plies = 0
    for _ in range(MAX_PLIES + 4):
        mover, waiter = sides[turn]
        reply = mover.command(f"genmove {turn}", timeout=args.timeout)
        if not reply.ok:
            # NoPass: no legal placement is the end of the game, not an error.
            break
        move = parse_move(reply.text)
        if move is None or move[0] == "pass":
            passes += 1
            if passes >= 2:
                break
            for engine in (red, black):
                engine.command(f"play {turn} pass")
            turn = "black" if turn == "red" else "red"
            plies += 1
            continue
        passes = 0
        cell, number = move
        applied = True
        for engine in (red, black):
            if not engine.command(f"play {turn} {cell} {number}").ok:
                applied = False
        if not applied:
            break
        plies += 1
        if plies >= MAX_PLIES:
            # The board is full: the game is over, and the side to move is the
            # one that did not just play.  `final_margin` asks the engine for
            # *its* view, and the engine refuses a side that is not to move, so
            # this flip is what makes the last ply of a full game readable.
            turn = "black" if turn == "red" else "red"
            break
        turn = "black" if turn == "red" else "red"
    margin = final_margin(red, turn, args.timeout)
    winner = "red" if margin > 0 else ("black" if margin < 0 else "draw")
    return {"winner": winner, "red_name": red_name, "margin": margin, "plies": plies}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", default=str(ROOT / "build" / "shuyi_engine.exe"))
    parser.add_argument("--env-a", action="append", default=[], metavar="KEY=VALUE",
                        help="环境变量，只给 A 侧的引擎进程（可重复）")
    parser.add_argument("--env-b", action="append", default=[], metavar="KEY=VALUE",
                        help="同上，B 侧")
    parser.add_argument("--model", required=True, help="两边用同一个模型，只比配置")
    parser.add_argument("--config-a", default="", help="A 侧的 shuyi.cfg（空 = 默认）")
    parser.add_argument("--config-b", default="")
    parser.add_argument("--games", type=int, default=400)
    parser.add_argument("--visits", type=int, default=512)
    parser.add_argument("--a", type=float, default=1.0)
    parser.add_argument("--ruleset", default="nopass")
    parser.add_argument("--json", default="", help="把结果写成 json（给排行榜/报告用）")
    # 逐局打印：一局一行的 margin 和手数。汇总数字看不出“某一方从没赢过”这类
    # 结构性问题，而那种结果必须能当场看见。
    parser.add_argument("--verbose", action="store_true", help="每局打印 margin 和手数")
    # 引擎的搜索是确定性的：同一个 seed、同一局面，选点一模一样。不换 seed 的话
    # 400 局其实是同两条对局重放 400 遍（先手各一条），Elo 只有一个样本，而且
    # 这个错误不会自己暴露——赢的那条一直赢，所以 --verbose 和这里的去重计数是
    # 这个度量唯一的自检。换 seed 只能在启动时读配置，所以每局重启两个引擎。
    parser.add_argument("--vary-seed", action="store_true",
                        help="每局换一个 search.seed（重启引擎），否则整场比赛是同一局的重放")
    parser.add_argument("--seed-base", type=int, default=1)
    # A CPU backend needs seconds per move; the default client timeout would fire
    # long before a 512-visit search finishes.
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()
    for side in ("a", "b"):
        pairs = {}
        for item in getattr(args, f"env_{side}"):
            key, _, value = item.partition("=")
            pairs[key] = value
        setattr(args, f"env_{side}", pairs)

    def spawn(cfg, side="a"):
        extra = [f"--config={cfg}"] if cfg else []
        env = dict(os.environ)
        env.update(getattr(args, f"env_{side}") or {})
        return EngineProcess(args.engine, cwd=str(ROOT), args=extra, env=env)

    def seeded_config(cfg, seed, directory):
        """基础配置的副本 + 一行 search.seed。

        引擎只为 `--config` 读一个文件，所以 seed 必须写进那份副本；空配置直接
        写成只有 seed 的一行，其余键仍是引擎自己的默认值。
        """
        text = Path(cfg).read_text(encoding="utf-8") if cfg else ""
        path = Path(directory) / f"seed_{seed}.cfg"
        path.write_text(f"{text}\nsearch.seed = {seed}\n", encoding="utf-8")
        return str(path)

    def prepare(engine, name):
        if args.ruleset:
            engine.command(f"ruleset {args.ruleset}")
        reply = engine.command(f"set_model {Path(args.model).resolve()}")
        if not reply.ok:
            raise SystemExit(f"set_model for {name} refused: {reply.text}")
        backend = engine.command("set_backend cuda")
        if not backend.ok:
            print(f"note: {name} runs on the CPU backend ({backend.text})", flush=True)

    a_wins = b_wins = draws = 0
    margins = []
    signatures = []

    def play_one(engine_a, engine_b, game):
        nonlocal a_wins, b_wins, draws
        a_is_red = game % 2 == 0
        red, black = (engine_a, engine_b) if a_is_red else (engine_b, engine_a)
        played = play_game(red, black, "A" if a_is_red else "B", args)
        margins.append(played["margin"] if a_is_red else -played["margin"])
        signatures.append((played["margin"], played["plies"]))
        winner = played["winner"]
        if winner == "draw":
            draws += 1
        elif (winner == "red") == a_is_red:
            a_wins += 1
        else:
            b_wins += 1
        if args.verbose:
            print(f"game {game + 1}: A={'red' if a_is_red else 'black'} "
                  f"winner={winner} margin_a={margins[-1]:+.1f} plies={played['plies']}",
                  flush=True)
        done = game + 1
        if done % 10 == 0 or done == args.games:
            print(f"match {done}/{args.games} A={a_wins} B={b_wins} D={draws}", flush=True)

    if args.vary_seed:
        with tempfile.TemporaryDirectory() as tmp:
            for game in range(args.games):
                cfg_a = seeded_config(args.config_a, args.seed_base + 2 * game, tmp)
                cfg_b = seeded_config(args.config_b, args.seed_base + 2 * game + 1, tmp)
                with spawn(cfg_a, "a") as engine_a, spawn(cfg_b, "b") as engine_b:
                    prepare(engine_a, "A")
                    prepare(engine_b, "B")
                    play_one(engine_a, engine_b, game)
    else:
        with spawn(args.config_a) as engine_a, spawn(args.config_b) as engine_b:
            prepare(engine_a, "A")
            prepare(engine_b, "B")
            for game in range(args.games):
                play_one(engine_a, engine_b, game)

    total = a_wins + b_wins + draws
    score_a = (a_wins + 0.5 * draws) / total if total else 0.0
    # Elo from the score; the standard error of a 400-game match is ~17 Elo, so
    # anything inside +-25 is a tie as far as this instrument can tell.
    elo = 400.0 * math.log10(score_a / (1.0 - score_a)) if 0.0 < score_a < 1.0 else float("inf")
    distinct = len(set(signatures))
    print(f"score_a={score_a:.4f} elo={elo:+.1f} distinct_games={distinct}/{total}")
    if distinct < 0.8 * total:
        print(f"warn: {total} games produced only {distinct} distinct results; "
              f"the search is deterministic and the seed was not varied "
              f"(--vary-seed), so this is a {distinct}-game sample", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps({
            "a": args.config_a or "default", "b": args.config_b or "default",
            "model": Path(args.model).name, "games": total, "a_wins": a_wins,
            "b_wins": b_wins, "draws": draws, "score_a": score_a, "elo": elo,
            "visits": args.visits, "a_value": args.a, "ruleset": args.ruleset,
            "vary_seed": args.vary_seed, "distinct_games": distinct,
            "mean_margin_a": sum(margins) / len(margins) if margins else 0.0,
        }, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
