#!/usr/bin/env python3
"""模型排行榜：读二维 CSV 里的胜负结果，算 ELO。

表格就是数据
------------
`runs/leaderboard/matches_<visits>.csv`：

    model,random,b4c32-s5960-d80938,b6c96-s13520-d183077
    random,—,0-0-120,0-0-120
    b4c32-s5960-d80938,120-0-0,—,87-0-33

格子 = 行方对列方的 `胜-和-负`，空格 = 没打过，对角线是 `—`。
想改结果就改这个文件：改一个三角就够了，另一边空着会自动镜像；
两边都填但互相矛盾时会警告。程序不写表格（`--import-existing` 除外，
那是把历史评测一次性填进来的入口）。

它只做一件事
------------
读表格 → 拟合多对手部分，单对手分支按直接对局分差接入，
**random 钉在 0**，附 200 次 bootstrap 的 95% 区间 → 打印排行榜 + 写
`runs/leaderboard/leaderboard.md`。不同 `visits` 各是一张表、各算各的，
从不混在一起（混预算等于比较不同搜索量）。

    python training/leaderboard.py                 # 读所有 matches_*.csv
    python training/leaderboard.py --visits 500    # 只看一个预算
    python training/leaderboard.py --import-existing   # 把历史评测填进 CSV（一次性）
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from elo import bootstrap_ci, elo_from_score, fit_elo, fit_elo_checked  # noqa: E402

from evalconfig import KOMI_BY_RULESET, board_directory

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "runs" / "leaderboard"
PSEUDO = ("random", "pruning", "mcts")


# ---------------------------------------------------------------------------
# 表格 ↔ (名字, 对局)
# ---------------------------------------------------------------------------
def parse_cell(text: str):
    text = (text or "").strip().replace("–", "-").replace("—", "-")
    if not text or text == "-":
        return None
    parts = text.split("-")
    if len(parts) != 3:
        raise ValueError(f"格子要写成 胜-和-负，读到 {text!r}")
    wins, draws, losses = (int(part) for part in parts)
    if min(wins, draws, losses) < 0 or wins + draws + losses == 0:
        return None
    return wins, draws, losses


def read_table(path: Path):
    """(名字顺序, 对称化的 results[(a, b)] = (win, draw, loss))"""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return [], {}
    header = [cell.strip() for cell in rows[0][1:]]
    order: list[str] = []
    raw: dict[tuple[str, str], tuple[int, int, int]] = {}
    for row in rows[1:]:
        if not row or not row[0].strip():
            continue
        name = row[0].strip()
        order.append(name)
        for col, text in zip(header, row[1:]):
            try:
                parsed = parse_cell(text)
            except ValueError as error:
                raise SystemExit(f"{path.name}: {name} vs {col}: {error}")
            if parsed:
                raw[(name, col)] = parsed
    for name in header:
        if name not in order:
            order.append(name)
    results: dict[tuple[str, str], tuple[int, int, int]] = {}
    for (a, b), value in raw.items():
        results[(a, b)] = value
        mirror = (value[2], value[1], value[0])
        if (b, a) in raw:
            if raw[(b, a)] != mirror:
                print(f"warning: {path.name}: {a} vs {b} 与 {b} vs {a} 矛盾", file=sys.stderr)
        else:
            results[(b, a)] = mirror
    return order, results


# ---------------------------------------------------------------------------
# 排行榜
# ---------------------------------------------------------------------------
def decisive(wins: int, draws: int, losses: int) -> bool:
    """这一格两个方向都赢过 = 能读出分差；一边倒的格子只能读出"强很多"。

    20-0 换写成 17-3 是编数据：那 3 局没下过。这种格子只含不等式信息，所以不进
    拟合，只在表里标成 `≥`；评分只用两边都赢过至少一局的格子。
    """
    return wins > 0 and losses > 0


def fit_ladder(names, pairs, reference, offset=0):
    """Fit the multi-opponent graph, then restore single-opponent branches."""
    neighbors = {name: {} for name in names}
    for index, (a, b, *_) in enumerate(pairs):
        neighbors[a][b] = neighbors[b][a] = index
    pending = deque(name for name in names if name != reference and len(neighbors[name]) == 1)
    branches = []
    while pending:
        name = pending.popleft()
        if len(neighbors[name]) != 1:
            continue
        parent, index = neighbors[name].popitem()
        del neighbors[parent][name]
        branches.append((name, parent, index))
        if parent != reference and len(neighbors[parent]) == 1:
            pending.append(parent)
    leaves = {name for name, _, _ in branches}
    core = [name for name in names if name not in leaves]
    branch_edges = {index for _, _, index in branches}
    core_edges = [index for index in range(len(pairs)) if index not in branch_edges]
    name_index = {name: index for index, name in enumerate(names)}

    def fit(results, start=None):
        core_results = [results[i] for i in core_edges]
        if start is None:
            values, moved = fit_elo_checked(core, core_results)
            if moved > 1.0:
                print(f"warning: 榜单拟合未收敛，最后一步移动 {moved:.1f} Elo", file=sys.stderr)
        else:
            core_start = [start[name_index[name]] for name in core]
            mean = sum(core_start) / len(core_start)
            values = fit_elo(core, core_results, start=[value - mean for value in core_start])
        ratings = dict(zip(core, values))
        for name, parent, index in reversed(branches):
            a, _, wins, draws, losses, _ = results[index]
            score_a, score_b = wins + draws / 2, losses + draws / 2
            # A bootstrap draw can be a sweep even when the original was mixed.
            if min(score_a, score_b) == 0:
                score_a += 0.5
                score_b += 0.5
            gap = elo_from_score(score_a / (score_a + score_b))
            ratings[name] = ratings[parent] + (gap if name == a else -gap)
        zero = ratings[reference] - offset
        return [ratings[name] - zero for name in names]

    return fit


def leaderboard(path: Path, anchor: str = "random"):
    """(名字, 分数, 区间, 局数, 锚信息)。

    锚如果是 `random`，它只和梯子最下面那一档下过，而且必然是一边倒（40-0 之类）。
    这一格给出的不是点估计而是下界，所以整张表按"最下面那一档 = 这个下界"平移：
    绝对值全部偏保守，但 random 仍然是 0，换预算也不会挪零点。
    """
    order, results = read_table(path)
    pairs = [(a, b, wins, draws, losses, 1.0)
             for (a, b), (wins, draws, losses) in results.items()
             if a < b and decisive(wins, draws, losses)]
    games = sum(wins + draws + losses for (_, _, wins, draws, losses, _) in pairs)
    if not pairs:
        return order, {}, {}, games, {}
    names = sorted({name for (a, b, *_) in pairs for name in (a, b)})

    # A table with no path between two groups has no rating for one of them: the
    # prior alone would place both at zero and quietly compress everything toward
    # it.  Rate the anchor's group, and say what was left out.
    groups = components(names, {(a, b): None for a, b, *_ in pairs})
    if len(groups) > 1:
        home = next((g for g in groups if anchor in g), groups[0])
        stranded = [g for g in groups if g is not home]
        print(f"warning: {path.name}: {len(groups)} 个互不相连的组；只给含 {anchor} 的那组"
              f"（{len(home)} 个模型）定分，另 {sum(len(g) for g in stranded)} 个没有连上："
              + "; ".join(", ".join(sorted(g)[:3]) + ("…" if len(g) > 3 else "")
                          for g in stranded), file=sys.stderr)
        names = sorted(home)
        pairs = [p for p in pairs if p[0] in home and p[1] in home]

    info: dict = {}
    reference, offset = None, 0.0
    if anchor in names:
        reference = anchor
        info = {"kind": "played"}
    else:
        # The anchor itself has no decisive game: use its one-sided result against
        # the bottom rung as the absolute reference.
        for (a, b), (wins, draws, losses) in results.items():
            if anchor not in (a, b):
                continue
            other = b if a == anchor else a
            if other not in names:
                continue
            scored, conceded = (losses, wins) if a == anchor else (wins, losses)
            total = wins + draws + losses
            if scored == total:
                bound = elo_gap(wilson_lower(scored, total))
            elif conceded == total:
                bound = -elo_gap(wilson_lower(conceded, total))
            else:
                continue
            reference, offset = other, bound
            info = {"kind": "bound", "from": other, "bound": bound, "games": total}
            break
    if reference is None:
        # Keep a fixed origin for an unanchored tree as its leaves are removed.
        reference = next(name for name in order if name in names)
    pairs.sort()
    fit = fit_ladder(names, pairs, reference, offset)
    rating = fit(pairs)
    ratings = dict(zip(names, rating))
    intervals = dict(zip(names, bootstrap_ci(names, pairs, start=rating, fit_sample=fit)))
    return order, ratings, intervals, games, info


def components(order, results) -> list[list[str]]:
    """Groups that never played each other: their relative Elo is arbitrary.

    A rating is only defined relative to someone.  Two groups with no game between
    them are connected only through the prior, so the number is a guess dressed up
    as a measurement -- the table says so instead of hiding it.
    """
    seen: dict[str, str] = {}
    parent: dict[str, str] = {name: name for name in order}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), _value in results.items():
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    groups: dict[str, list[str]] = {}
    for name in order:
        groups.setdefault(find(name), []).append(name)
    del seen
    return sorted(groups.values(), key=lambda group: -len(group))


def wilson_lower(wins: float, n: int, z: float = 1.96) -> float:
    """胜率的 95% 下界：20-0 只说明"至少 0.83"，不足以给出更大的分差。"""
    if n == 0:
        return 0.0
    p = wins / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half)


def elo_gap(score: float) -> float:
    """400*log10(p/(1-p)), clipped so a 20-0 cell stays a finite lower bound."""
    score = min(0.99, max(0.01, score))
    return 400.0 * math.log10(score / (1.0 - score))


def render(path: Path, anchor: str = "random") -> list[str]:
    """One table as a ladder: 每一档只和它下面那一档比。

    实力差太远的对局（20-0）只给出下界，所以名次表旁边写的是"相对下一档"
    的结果和分差，而不是一个假装精确的绝对值。
    """
    order, results = read_table(path)
    _, ratings, intervals, games, anchor_info = leaderboard(path, anchor)
    visits = path.stem.split("_")[1]
    total_cells = sum(1 for (a, b) in results if a < b)
    onesided = sum(1 for (a, b), (w, d, l) in results.items()
                   if a < b and not decisive(w, d, l))
    lines = [f"## {visits} visits — {games} 局能读出分差，{len(order)} 个参赛者", ""]
    if not ratings:
        return lines + ["（还没有数据）", ""]
    if onesided:
        lines += [f"> 表里 {total_cells} 个格子里有 {onesided} 个是一边倒（20-0 之类）。"
                  "它们只说明「强很多」，读不出分差，所以**不参与拟合、也没有被改写成别的比分**；"
                  "评分只用两边都赢过至少一局的格子。", ""]
    if anchor_info.get("kind") == "bound":
        lines += [f"> 绝对分的锚：`{anchor_info['from']}` 跟 `{anchor}` 下了 "
                  f"{anchor_info['games']} 局全胜，这一格只能给 95% 下界 "
                  f"{anchor_info['bound']:+.0f}。整张表按这个下界平移，"
                  "所以每个数都是**保守下界**，不是点估计。", ""]
    elif anchor not in order:
        lines += [f"> 这张表没有 `{anchor}`，分数是相对池子算的，不是绝对分。", ""]
    ranked = sorted((name for name in order if name in ratings),
                    key=lambda name: -ratings[name])
    unrated = [name for name in order if name not in ratings]
    lines.append("| # | 模型 | ELO | 95% CI | 对下一档 | 分差 |")
    lines.append("| ---: | --- | ---: | --- | --- | ---: |")
    for index, row in enumerate(ranked):
        ci = intervals.get(row)
        ci_text = f"[{ci[0]:+.0f}, {ci[1]:+.0f}]" if ci else "—"
        below = ranked[index + 1] if index + 1 < len(ranked) else None
        cell, gap = "·", ""
        if below:
            value = results.get((row, below))
            if value:
                wins, draws, losses = value
                total = wins + draws + losses
                cell = f"{wins}-{draws}-{losses}"
                if wins == total or losses == total:
                    # 一边全胜：只有一个下界（20-0 的 95% 下界约 +287），没有点估计。
                    bound = (wilson_lower(wins, total) if wins == total
                             else 1.0 - wilson_lower(losses, total))
                    gap = f"≥ {elo_gap(bound):+.0f}"
                else:
                    gap = f"{elo_gap((wins + 0.5 * draws) / total):+.0f}"
        lines.append(f"| {index + 1} | `{row}` | {ratings[row]:+.0f} | {ci_text} | "
                     f"{cell} | {gap} |")
    if unrated:
        lines += ["", "只有一边倒的对局、评不出分的：" +
                  "、".join(f"`{name}`" for name in unrated) + "。"]
    return lines + [""]


def compare(paths: list[Path], anchor: str) -> list[str]:
    """同一批模型在不同预算下的绝对分：涨了还是没涨。

    只有 `random` 当锚时这些数才是"绝对棋力"：random 与搜索量无关，拿它当 0
    分，换预算也不会把零点挪走。用别的锚时数字只能横向看，表头会写明。
    """
    tables = []
    skipped = []
    sparse = []
    for path in paths:
        order, results = read_table(path)
        if anchor not in order:
            skipped.append(path.stem.split("_")[1])
            continue
        _, ratings, intervals, games, anchor_info = leaderboard(path, anchor)
        if ratings:
            label = path.stem.split("_")[1]
            need = len(order) * (len(order) - 1) // 2
            played = sum(1 for (a, b) in results if a < b)
            if need and played < 0.9 * need:
                sparse.append(f"{label}（{played}/{need} 对）")
            tables.append((label, ratings, intervals, games))
    if len(tables) < 2:
        return ["", "（少于两张带锚的表，没有可比的预算）", ""]
    tables.sort(key=lambda item: int(item[0]))
    names = sorted({name for _, ratings, _, _ in tables for name in ratings},
                   key=lambda name: -sum(r.get(name, -1e9) for _, r, _, _ in tables) / len(tables))
    kind = "绝对分（random = 0）" if anchor == "random" else f"相对分（{anchor} = 0）"
    lines = ["", "## 同一模型跨预算对比", "",
             f"{kind}。括号里是相对最便宜一张表的差。", ""]
    lines.append("| 模型 | " + " | ".join(f"{label} visits" for label, _, _, _ in tables) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in tables) + " |")
    base_label, base_ratings, _, _ = tables[0]
    for name in names:
        first = base_ratings.get(name)
        cells = []
        for label, ratings, intervals, _ in tables:
            value = ratings.get(name)
            if value is None:
                cells.append("·")
                continue
            delta = value - first if first is not None else 0.0
            mark = "" if label == base_label else f" ({delta:+.0f})"
            cells.append(f"{value:+.0f}{mark}")
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

    lines += ["", "> 算力变大时同一个模型的绝对分只应该涨或不动；括号里是负的，",
              "> 说明那个格子被 20-0 压住了，只能当下界读。", ""]
    if skipped:
        lines += ["", f"> 这些预算的表里没有 `{anchor}`，跨表比不了，已略过："
                  + ", ".join(skipped) + "。", ""]
    if sparse:
        lines += ["", "> 这些表只下了一部分对局（" + "、".join(sparse) + "）。", ""]
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--visits", default="",
                    help="只看一个预算（默认读 runs/leaderboard/matches_*.csv 全部）")
    ap.add_argument("--ruleset", choices=KOMI_BY_RULESET)
    ap.add_argument("--komi", type=float)
    ap.add_argument("--legacy", action="store_true", help="show historical unscoped tables")
    ap.add_argument("--anchor", default="random",
                    help="把它的分数定为 0（默认 random；没有 random 时可用某个模型）")
    ap.add_argument("--all", action="store_true",
                    help="also show tables that hold only engine kinds")
    ap.add_argument("--import-existing", action="store_true",
                    help="把 runs/eval 下新的评测结果填进 CSV，然后照常算榜")
    ap.add_argument("--write-ladder", type=Path, default=None,
                    help="写一份梯子顺序（最弱在前），给 roundrobin.py --ladder 用")
    args = ap.parse_args(argv)

    if args.import_existing:
        from leaderboard_import import import_all
        import_all(OUT)

    if args.legacy and (args.ruleset is not None or args.komi is not None):
        ap.error("--legacy cannot be combined with --ruleset or --komi")
    ruleset = args.ruleset or "nopass"
    komi = KOMI_BY_RULESET[ruleset] if args.komi is None else args.komi
    scope = board_directory(OUT, ruleset, komi)
    if args.legacy or (args.ruleset is None and args.komi is None and not scope.exists()):
        scope = OUT
    description = "历史榜（原表，评测条件未经复核）" if scope == OUT else f"{ruleset} · A={komi:g}"
    print(description)

    paths = []
    for path in sorted(scope.glob("matches_*.csv")):
        if args.visits and path.stem != f"matches_{args.visits}":
            continue
        order, _results = read_table(path)
        # A table of engine kinds (random/pruning/mcts) is a fine measurement but
        # not a model ranking: leave it out unless it is asked for.
        if args.all or any(name not in PSEUDO for name in order):
            paths.append(path)
    if not paths:
        print(f"{scope} 下没有 matches_*.csv：先用 --import-existing 填，或手工建一张表")
        return 1

    lines = ["# 模型排行榜", "",
             f"评测条件：{description}。",
             "格子是 `胜-和-负`（从行方看），`·` = 没打过。",
             f"ELO 以 **{args.anchor} = 0** 为锚。单对手分支按直接对局分差接入。",
             "95% 区间由 200 次 bootstrap 估计。",
             "不同 visits 从不混算。", ""]
    for path in paths:
        lines += render(path, args.anchor)
        _, ratings, _, _, _ = leaderboard(path, args.anchor)
        if ratings:
            top = sorted(ratings.items(), key=lambda kv: -kv[1])[:5]
            print(f"{path.stem.split('_')[1]:>5} visits: " +
                  ", ".join(f"{name} {value:+.0f}" for name, value in top))
    lines += compare(paths, args.anchor)
    path = scope / "leaderboard.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path}")

    if args.write_ladder:
        lines_out = ladder_order(paths)
        args.write_ladder.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
        print(f"wrote {args.write_ladder} ({len(lines_out)} rungs, weakest first)")
    return 0


def ladder_order(paths: list[Path]) -> list[str]:
    """各档的平均名次（最弱在前），用来排下一轮的梯子。

    单看一张表会把偶然的次序当成真的，所以在所有带模型的表上取平均名次：
    名次比分数稳，分数在不同预算之间还不能直接比。
    """
    ranks: dict[str, list[float]] = {}
    for path in paths:
        order, _results = read_table(path)
        names = [name for name in order if name not in PSEUDO]
        if len(names) < 2:
            continue
        _, ratings, _, _, _ = leaderboard(path)
        ranked = sorted(names, key=lambda name: -ratings.get(name, -1e9))
        for index, name in enumerate(ranked):
            ranks.setdefault(name, []).append(index)
    if not ranks:
        raise SystemExit("no table with at least two models: cannot write a ladder")
    return sorted(ranks, key=lambda name: -sum(ranks[name]) / len(ranks))


if __name__ == "__main__":
    raise SystemExit(main())
