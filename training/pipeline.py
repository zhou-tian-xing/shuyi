#!/usr/bin/env python3
"""Shuyi generation pipeline: one GPU binary does every position-generating step.

Design (and why it looks like this)
-----------------------------------
Branching factor at the start of a game is 729 (81 cells x 9 numbers).  A tree
search with a few hundred visits therefore visits most moves once and produces a
policy target whose support is an artefact of the prior's ordering, not a
function of the position -- two generations were lost to exactly that, with
target entropy equal to uniform entropy and max probability *below* uniform.

So the pipeline bootstraps the prior before it asks the tree to do anything:

  generation 0     uniform-random games -> train   (value head only; teaches the
                                                    score function, policy target
                                                    is honestly uniform)
  generation 1..K  one-ply full-width value scan   (every legal move evaluated,
                                                    policy = softmax(Q/T) with T
                                                    scaled to the Q spread)
  generation K+1.. MCTS self-play at --visits      (only now is a prior worth
                                                    truncating)

Every position comes from `shuyi_selfplay_gpu` (C++ tree, batched CUDA
evaluation); training is `training/train_resnet.py` on CUDA.  There is no Python
MCTS in this loop and no CPU inference anywhere.

Each generation is gated on the *health of its targets* before any training
happens. A GPU arena with alternating colours measures strength while the
training chain advances in generation order.
"""
import argparse
import glob
import hashlib
import json
import re
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from elo import elo_from_score
from evalconfig import KOMI_BY_RULESET
from budget import deadline_exceeded  # noqa: E402  (same directory, no package)

REPO = Path(__file__).resolve().parents[1]  # repo root (training/..)
DEFAULT_SELFPLAY_GPU = REPO / "build" / "shuyi_selfplay_gpu"
DEFAULT_TRAINER = REPO / "training" / "train_resnet.py"
TOTAL_PLIES = 54
MOVES = 729
# KataGo's convention, with the architecture family spelled out: the external
# model we measured against is `tf3-b7c192nbt` -- 3 attention blocks, 7
# bottleneck blocks, 128-wide bottleneck (192 there, 2x that in the trunk).
# A trunk with attention blocks puts the count in front and marks itself `nbt`,
# so a v5 model reads `tf2-b4c128nbt-s12000-d600000.bin`.
NAME_TEMPLATE_RESNET = "b{blocks}c{channels}-s{steps}-d{data}"
NAME_TEMPLATE_NBT = "tf{tf}-b{blocks}c{channels}nbt-s{steps}-d{data}"


def default_name_template(attention_blocks=0):
    return NAME_TEMPLATE_NBT if attention_blocks else NAME_TEMPLATE_RESNET


def model_filename(template, blocks, channels, steps, data, attention_blocks=0):
    return template.format(blocks=blocks, channels=channels, steps=steps,
                           data=data, tf=attention_blocks)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message):
    print(f"[{now()}] {message}", flush=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_manifest(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"generations": []}


def resolve_binary(value):
    path = Path(value)
    if not path.exists() and os.name == "nt" and not path.suffix:
        candidate = Path(str(path) + ".exe")
        if candidate.exists():
            return candidate
    return path


SHARD_MAGIC = re.compile(rb"SYSELF[0-9]\x00")


def shard_stats(path):
    """Row count from a shard header, 0 if the file is not a shard.

    The magic is matched by pattern, not by a fixed list: the list used to stop at
    SYSELF4, so every SYSELF5 generation -- the format the self-play binary has
    written since the root-value change -- read back as "0 samples" and the run
    aborted right after producing its data.  A pattern accepts the next version
    without another edit; `training/tests/test_pipeline_shards.py` pins it.
    """
    try:
        with open(path, "rb") as f:
            magic = f.read(8)
            version, count = struct.unpack("<II", f.read(8))
        if not SHARD_MAGIC.fullmatch(magic):
            return 0
        return int(count)
    except (OSError, struct.error):
        return 0


def run_command(cmd, log_path, dry_run=False, capture=None):
    """Run a child process, stream its output, and return the lines it printed."""
    printable = " ".join(str(part) for part in cmd)
    log(f"$ {printable}")
    if dry_run:
        return []
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    lines = []
    with open(log_path, "w", encoding="utf-8", errors="replace") as log_file:
        log_file.write(printable + "\n")
        log_file.flush()
        process = subprocess.Popen(
            [str(part) for part in cmd],
            cwd=str(REPO),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        try:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log_file.write(line)
                log_file.flush()
                lines.append(line.rstrip("\n"))
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
            raise
        code = process.wait()
    if code != 0:
        tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError(f"command failed ({code}): {printable}\n{tail}")
    return lines


def parse_json_line(lines, prefix):
    for line in reversed(lines):
        if line.startswith(prefix):
            return json.loads(line[len(prefix):].strip())
    return {}


class Plan:
    """Measured throughput, used to size a generation before spending the GPU."""

    def __init__(self, evals_per_sec):
        self.evals_per_sec = max(1.0, float(evals_per_sec))

    def selfplay_seconds(self, games, visits):
        # One evaluation per simulation; ~15% is tree bookkeeping and sampling.
        return games * TOTAL_PLIES * visits / (self.evals_per_sec * 0.85)

    def oneply_seconds(self, games):
        return games * TOTAL_PLIES * MOVES / self.evals_per_sec

    def games_for_budget(self, budget_seconds, visits, share):
        per_game = TOTAL_PLIES * visits / (self.evals_per_sec * 0.85)
        return int(max(1, budget_seconds * share / max(1e-9, per_game)))

    def describe(self, args):
        table = [
            ("random gen0", f"{args.games_per_gen} games", "~0 (no network)"),
            (
                f"oneply (gens 1..{args.oneply_gens})",
                f"{args.games_per_gen} games x {MOVES} evals/ply",
                f"{self.oneply_seconds(args.games_per_gen) / 60:.1f} min",
            ),
            (
                f"mcts (gens {args.oneply_gens + 1}..)",
                f"{args.games_per_gen} games x {args.visits} visits",
                f"{self.selfplay_seconds(args.games_per_gen, args.visits) / 60:.1f} min",
            ),
            (
                "arena",
                f"{args.arena_games} games x {self.arena_visits(args)} visits",
                f"{self.selfplay_seconds(args.arena_games, self.arena_visits(args)) / 60:.1f} min",
            ),
        ]
        return table

    def arena_visits(self, args):
        return args.arena_visits or args.visits


def bench(plan_args, selfplay_bin, model, chunk=1024):
    """Measure forward-pass throughput on this GPU; returns evals/s at the batch we use."""
    lines = run_command(
        [str(selfplay_bin), "--model", str(model), "--mode", "bench", "--chunk", str(chunk)],
        plan_args / "logs" / "bench.log",
    )
    best = 0.0
    for line in lines:
        parts = line.split()
        if len(parts) == 3 and parts[0].isdigit() and parts[1].replace(".", "", 1).isdigit():
            best = max(best, float(parts[2]))
    if best <= 0.0:
        raise RuntimeError("bench produced no throughput numbers")
    return best


def generate(args, gen_dir, gen, mode, model):
    shard = gen_dir / "selfplay" / "shard_000.bin"
    shard.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(args.selfplay_gpu),
        "--mode", mode,
        "--games", str(args.games_per_gen),
        "--batch-games", str(min(args.games_per_gen, args.batch_games)),
        "--groups", str(args.groups),
        "--stats",
        "--ruleset", args.ruleset,
        "--opening", str(args.opening),
        "--komi", str(args.komi),
        "--temp-moves", str(args.temp_moves),
        "--temperature", str(args.temperature),
        "--seed", str(args.seed + gen * 100000),
        "--chunk", str(args.chunk),
        "--out", str(shard),
    ]
    if mode != "random":
        cmd += ["--model", str(model)]
    if mode in ("selfplay", "oneply"):
        cmd += ["--surprise-weight", str(args.surprise_weight)]
    if mode == "oneply":
        cmd += ["--oneply-temp-scale", str(args.oneply_temp_scale)]
    if mode == "selfplay":
        cmd += [
            "--visits", str(args.visits),
            "--root-k", str(args.root_k),
            "--top-k", str(args.top_k),
            "--noise", str(args.noise),
            "--dirichlet", str(args.dirichlet),
        ]
    started = time.time()
    lines = run_command(cmd, gen_dir / "logs" / f"{mode}.log", args.dry_run)
    total = 0 if args.dry_run else shard_stats(shard)
    if not args.dry_run and total <= 0:
        raise RuntimeError(f"generation {gen}: {mode} produced no samples")
    stats = parse_json_line(lines, "TARGET_STATS")
    log(f"generation {gen}: {mode} produced {total} positions in {time.time() - started:.1f}s")
    return shard, total, stats


def expand_shards(patterns):
    """Expand --init-data: files, globs, or directories (searched recursively)."""
    found = []
    for pattern in patterns:
        path = Path(pattern)
        if path.is_dir():
            found.extend(sorted(str(p) for p in path.rglob("*.bin")))
            continue
        hits = sorted(glob.glob(str(path)))
        if not hits:
            raise SystemExit(f"--init-data matched nothing: {pattern}")
        found.extend(hits)
    if not found:
        raise SystemExit("--init-data matched no shards")
    return found


def check_targets(args, gen, mode, total, stats):
    """Refuse to train on a target distribution that cannot teach a policy."""
    if args.dry_run or not stats:
        return None
    if mode == "random":
        # Generation 0 is deliberate ignorance: the policy target is uniform over
        # the legal moves and only the value head is trained. Gating it on policy
        # information would reject the bootstrap itself.
        log(f"generation {gen}: random-play bootstrap, policy targets are uniform by design")
        return {"mode": mode, "positions": total, "note": "uniform policy by design"}
    support = float(stats.get("support", 0.0))
    entropy = float(stats.get("entropy", 0.0))
    max_prob = float(stats.get("max_prob", 0.0))
    legal = float(stats.get("legal", 0.0))
    cell_ratio = float(stats.get("cell_ratio", 1.0))
    number_mass = float(stats.get("number_mass", 0.0))
    if legal <= 1.0:
        raise RuntimeError(f"generation {gen}: target legal count is {legal:.1f}")
    uniform_entropy = __import__("math").log(legal)
    uniform_prob = 1.0 / legal
    ratio = entropy / uniform_entropy if uniform_entropy > 0 else 1.0
    record = {
        "mode": mode,
        "positions": total,
        "legal": legal,
        "support": support,
        "entropy": entropy,
        "entropy_ratio": ratio,
        "max_prob": max_prob,
        "max_prob_vs_uniform": max_prob / uniform_prob,
        "number_mass": number_mass,
        "cell_ratio": cell_ratio,
    }
    log(
        f"generation {gen}: targets legal={legal:.1f} support={support:.1f} "
        f"entropy={entropy:.3f} ({ratio:.3f} of uniform) "
        f"peak={max_prob:.4f} ({max_prob / uniform_prob:.2f}x uniform) "
        f"number_mass={number_mass:.3f} cell_ratio={cell_ratio:.3f}"
    )
    # cell_ratio near 1.0 is the exact signature of the wasted generations: all of
    # the mass on one number, cells arbitrary, so the policy head could only learn
    # the number.
    if cell_ratio > args.max_cell_ratio:
        raise RuntimeError(
            f"generation {gen}: the target does not distinguish cells "
            f"(cell_ratio {cell_ratio:.3f} > {args.max_cell_ratio}). "
            f"{number_mass:.1%} of the mass sits on a single number. "
            + (
                "The value network barely depends on where a stone goes, so this is a "
                "generation-0 sizing problem, not a search problem: train gen0 on more "
                "games and epochs so the value head sees the spatial structure."
                if mode == "oneply"
                else "Increase --visits (rule of thumb: >= 20 x root-k) or lower --root-k."
            )
        )
    if max_prob < args.min_max_prob_ratio * uniform_prob:
        raise RuntimeError(
            f"generation {gen}: policy targets peak at {max_prob:.4f}, only "
            f"{max_prob / uniform_prob:.2f}x uniform ({uniform_prob:.4f}); nothing to learn. "
            f"Increase --visits/--root-k or use oneply."
        )
    if ratio > args.max_entropy_ratio:
        raise RuntimeError(
            f"generation {gen}: policy targets are too close to uniform "
            f"(entropy ratio {ratio:.3f} > {args.max_entropy_ratio}). "
            f"The search added no information; increase --visits/--root-k or use oneply."
        )
    return record


def train(args, gen_dir, gen, shards, init_model):
    candidate = gen_dir / "candidate.bin"
    checkpoint = gen_dir / "checkpoints" / "last.pt"
    summary = gen_dir / "train_summary.json"
    cmd = [
        args.python,
        str(args.trainer),
        "--data", *[str(path) for path in shards],
        "--out", str(candidate),
        "--checkpoint", str(checkpoint),
        "--summary", str(summary),
        "--log-csv", str(gen_dir / "train_metrics.csv"),
        "--channels", str(args.channels),
        "--blocks", str(args.blocks),
        "--input-planes", str(args.input_planes),
        "--arch", args.arch,
        "--ruleset", args.ruleset,
        "--epochs", str(args.epochs),
        "--batch", str(args.batch),
        "--max-samples", str(args.max_samples),
        "--lr", str(args.lr),
        "--value-weight", str(args.value_weight),
        "--score-weight", str(args.score_weight),
        "--val", str(args.val),
        "--seed", str(args.seed + gen * 101),
        "--device", args.device,
    ]
    if args.arch == "nbtft":
        # The v5 trunk is described by a block sequence and a bottleneck width,
        # not by a flat block count; the heads that ride on it (score, ownership)
        # are the same switches as for a resnet.
        cmd += [
            "--mid", str(args.mid),
            "--heads-nbt", str(args.heads_nbt),
        ]
        if args.trunk:
            cmd += ["--trunk", args.trunk]
        if args.ownership_weight > 0:
            cmd += ["--ownership-weight", str(args.ownership_weight)]
    if args.a_cond:
        cmd += [
            "--a-cond",
            "--a-anchor", str(args.a_anchor),
            "--a-range", str(args.a_range),
            "--a-anchor-fraction", str(args.a_anchor_fraction),
        ]
        if args.a_values:
            cmd += ["--a-values", args.a_values]
    if args.amp:
        cmd.append("--amp")
    else:
        cmd.append("--no-amp")
    if init_model is not None and Path(init_model).exists() and not args.train_from_scratch:
        cmd += ["--init-model", str(init_model)]
        # A v5 file carries BatchNorm folded into (weight, bias); model.train()
        # would normalise by batch statistics on top of that and overwrite the
        # stats that encode the fold.  Every generation warm starts, so every
        # generation has to keep the fold.
        if args.arch == "nbtft":
            cmd.append("--freeze-bn")
    if args.resume and checkpoint.exists():
        cmd += ["--resume", str(checkpoint)]
    run_command(cmd, gen_dir / "logs" / "train.log", args.dry_run)
    if args.dry_run or not summary.exists():
        return candidate, {}
    return candidate, json.loads(summary.read_text(encoding="utf-8"))


def arena(args, gen_dir, gen, candidate, previous, name_b=None, reference=None):
    out_dir = gen_dir / "arena"
    out_dir.mkdir(parents=True, exist_ok=True)
    match_json = out_dir / "match.json"
    seed = reference["seed"] if reference else args.seed + gen * 31337
    cmd = [
        str(args.selfplay_gpu),
        "--mode", "match",
        "--model", str(candidate),
        "--model-b", str(previous),
        "--name-a", f"gen_{gen:03d}",
        "--name-b", name_b or f"gen_{gen - 1:03d}",
        "--games", str(args.arena_games),
        # Two networks are loaded, and a tick splits its batch between them: at
        # batch B each net only sees ~B/2 positions.  Doubling the batch keeps
        # the per-net CUDA call the same size as in self-play.
        "--batch-games", str(min(args.arena_games, max(1, args.batch_games * 2))),
        "--visits", str(args.arena_visits or args.visits),
        "--ruleset", args.ruleset,
        "--opening", str(args.opening),
        "--komi", str(args.komi),
        "--chunk", str(args.chunk),
        "--seed", str(seed),
        "--json", str(match_json),
        "--csv", str(out_dir / "games.csv"),
    ]
    lines = run_command(cmd, gen_dir / "logs" / "arena.log", args.dry_run)
    if args.dry_run:
        return {"dry_run": True}
    result = parse_json_line(lines, "MATCH_RESULT")
    if not result:
        raise RuntimeError(f"generation {gen}: arena produced no result")
    # Measurement only: the chain always advances to this generation's model.  A
    # gate that could revert would mean later generations keep generating data
    # with an older net -- and "stronger in a match" does not imply "its data is
    # the right thing to train on".  Strength ranking is the ELO stage's job.
    result["above_threshold"] = float(result["score_a"]) >= args.promotion_threshold
    if reference:
        result["strength_reference"] = reference
        games = result["games"]
        score = (result["a_wins"] + 0.5 * result["draws"] + 0.5) / (games + 1)
        result["strength_elo"] = elo_from_score(score)
    log(
        f"generation {gen}: arena {result['a_wins']}/{result['draws']}/{result['b_wins']} "
        f"score={result['score_a']:.3f} (measurement only; chain advances)"
    )
    return result


def stage_elo(args, run_dir, gen, models, labels):
    """Round robin over the recent model pool; ratings, not a pairwise score."""
    out_dir = run_dir / "elo"
    out_dir.mkdir(parents=True, exist_ok=True)
    ratings_path = out_dir / f"ratings_gen_{gen:03d}.json"
    cmd = [
        args.python, str(args.elo),
        "--models", *[str(m) for m in models],
        "--labels", *labels,
        "--games", str(args.elo_games),
        "--visits", str(args.elo_visits or args.visits),
        "--komi", str(args.komi),
        "--opening", str(args.opening),
        "--ruleset", args.ruleset,
        "--bootstrap", str(args.elo_bootstrap),
        "--json", str(out_dir / f"matrix_gen_{gen:03d}.json"),
        "--ratings-json", str(ratings_path),
        "--selfplay-gpu", str(args.selfplay_gpu),
    ]
    run_command(cmd, gen_dir_log := (run_dir / f"gen_{gen:03d}" / "logs" / "elo.log"), args.dry_run)
    if args.dry_run or not ratings_path.exists():
        return {}
    data = json.loads(ratings_path.read_text(encoding="utf-8"))
    ranking = sorted(data["elo"].items(), key=lambda kv: -kv[1])
    log(
        f"generation {gen}: elo " +
        " ".join(f"{name}={rating:+.0f}" for name, rating in ranking)
    )
    return data


def parse_capacity(name):
    """'b6c64' -> (6, 64)."""
    text = name.strip().lower()
    if not text.startswith("b") or "c" not in text:
        raise SystemExit(f"bad capacity rung {name!r}, expected like b6c64")
    blocks, channels = text[1:].split("c", 1)
    return int(blocks), int(channels)


def next_rung(ladder, blocks, channels):
    rungs = [parse_capacity(item) for item in ladder.split(",") if item.strip()]
    for index, rung in enumerate(rungs):
        if rung == (blocks, channels):
            return rungs[index + 1] if index + 1 < len(rungs) else None
    for rung in rungs:
        if rung > (blocks, channels):
            return rung
    return None


def plateau_report(records, args):
    """Count consecutive comparable arena results since a meaningful new high."""
    reference = records[-1].get("arena", {}).get("strength_reference")
    if not reference or not args.plateau_generations:
        return None
    comparable = []
    for record in reversed(records):
        arena_result = record.get("arena", {})
        if arena_result.get("strength_reference") != reference:
            break
        comparable.append((record["gen"], arena_result["strength_elo"]))

    first_gen, first_elo = comparable[-1]
    start_elo = reference.get("start_elo")
    best_gen, best_elo = (first_gen, first_elo) if start_elo is None else (first_gen - 1, start_elo)
    since_high = 0
    measurements = comparable[:-1] if start_elo is None else comparable
    for gen, rating in reversed(measurements):
        if rating > best_elo and rating >= best_elo + args.plateau_margin:
            best_gen, best_elo = gen, rating
            since_high = 0
        else:
            since_high += 1
    review = since_high >= args.plateau_generations
    result = {
        "gen": records[-1]["gen"], "reference": reference,
        "best_elo": best_elo, "best_gen": best_gen,
        "generations_without_progress": since_high, "review": review,
    }
    if review:
        rung = next_rung(args.capacity_ladder, args.blocks, args.channels)
        if rung:
            result["architecture_candidate"] = f"b{rung[0]}c{rung[1]}"
    return result


def lineage_start(init_model) -> tuple[int, int]:
    """(steps, data) already behind `init_model`, read from its canonical name."""
    if not init_model:
        return 0, 0
    name = Path(init_model).stem
    match = re.search(r"-s(\d+)-d(\d+)$", name)
    if match:
        return int(match.group(1)), int(match.group(2))
    raise SystemExit(
        f"--init-model {init_model} does not carry -s<steps>-d<data>: the chain "
        f"cannot continue a monotonic counter from a name it cannot read")


def best_available_model() -> Path | None:
    """The model with the most training behind it, or None if the repo has none."""
    best = None
    for pattern in ("models/*.bin", "runs/training/*/models/*.bin"):
        for path in REPO.glob(pattern):
            match = re.search(r"-s(\d+)-d(\d+)$", path.stem)
            if not match:
                continue  # test fixtures have no counters
            steps, data = int(match.group(1)), int(match.group(2))
            if best is None or data > best[0]:
                best = (data, path)
    return best[1] if best else None


def replay_shards(run_dir, gen, count):
    shards = []
    for index in range(max(0, gen - count + 1), gen + 1):
        shards.extend(sorted((run_dir / f"gen_{index:03d}" / "selfplay").glob("shard_*.bin")))
    return shards


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="")
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--plan", action="store_true",
                        help="benchmark the GPU and print the cost table, then exit")
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--oneply-gens", type=int, default=2,
                        help="generations that use the one-ply value scan (gen 0 is random play)")
    parser.add_argument("--games-per-gen", type=int, default=2000)
    parser.add_argument("--arch", choices=("resnet", "nbtft"), default="resnet",
                        help="trunk architecture; nbtft writes SHUYINN5")
    parser.add_argument("--trunk", default=None, help="nbtft block sequence")
    parser.add_argument("--mid", type=int, default=128, help="nbtft bottleneck width")
    parser.add_argument("--heads-nbt", type=int, default=8, help="nbtft attention heads")
    parser.add_argument("--ownership-weight", type=float, default=0.0,
                        help="per-cell ownership head weight (needs SYSELF6 shards)")
    parser.add_argument("--visits", type=int, default=1024, help="MCTS visits per move")
    parser.add_argument("--arena-visits", type=int, default=0, help="0 = same as --visits")
    parser.add_argument("--arena-games", type=int, default=120)
    parser.add_argument("--arena-reference", default="",
                        help="measure each generation against this fixed model, using the same openings")
    parser.add_argument("--root-k", type=int, default=32, help="root children kept, 0 = all")
    parser.add_argument("--top-k", type=int, default=16, help="interior children kept, 0 = all")
    parser.add_argument("--batch-games", type=int, default=128)
    parser.add_argument("--groups", type=int, default=1,
                        help="concurrent game groups in self-play, each with its own model "
                             "instance and CUDA stream (1 = the pre-2026-11-25 behaviour)")
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--ruleset", choices=["classic", "blocking", "nopass"], default="nopass",
                        help="rule set: data and models are tagged with it (default nopass)")
    parser.add_argument("--komi", type=float, default=None,
                        help="points added to Red; default is per rule set: -0.5 classic "
                             "(Red 52%% at 0 in the 3080 run) and +1.26 blocking "
                             "(training/avalue.py measured A* = +1.26 at 192 visits); "
                             "nopass inherits the blocking value until it is measured "
                             "for that rule set")
    parser.add_argument("--opening", type=int, default=2)
    parser.add_argument("--temp-moves", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--noise", type=float, default=0.25)
    parser.add_argument("--dirichlet", type=float, default=0.3)
    parser.add_argument("--oneply-temp-scale", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--input-planes", type=int, default=37, choices=[19, 37])
    parser.add_argument("--init-model", default="",
                        help="warm start the chain from this .bin instead of a random gen0")
    parser.add_argument("--init-data", nargs="+", default=[],
                        help="shards used by the warm-start generation (files, globs or dirs)")
    parser.add_argument("--a-cond", action="store_true",
                        help="train a v4 model that takes the A value as an input "
                             "(see training/README.md, 'A as an input')")
    parser.add_argument("--a-anchor", type=float, default=None,
                        help="A the engine plays with; part of each epoch trains at it "
                             "(default: the same value as the game komi)")
    parser.add_argument("--a-range", type=float, default=4.0,
                        help="explore A uniformly in [-range, range]; small on purpose")
    parser.add_argument("--a-anchor-fraction", type=float, default=0.35)
    parser.add_argument("--max-samples", type=int, default=600000)
    parser.add_argument("--val", type=float, default=0.06)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--score-weight", type=float, default=0.0,
                        help="weight of the score head.  >0 trains an extra head that "
                             "predicts the exact margin, which is the only way the UI can "
                             "show an expected score in the middlegame: without it the "
                             "number exists only at solved positions")
    parser.add_argument("--a-values", default="",
                        help="comma-separated A values to train on (one per equivalence "
                             "class, e.g. -2.5,-1.5,-0.5,0.5,1.5,2.5).  Empty falls back to "
                             "the trainer's continuous --a-range draw, which teaches the "
                             "same label many times over")
    parser.add_argument("--surprise-weight", type=float, default=0.5,
                        help="share of each game's row budget spread by policy surprise "
                             "(0 = one row per position, 0.5 = KataGo's default).  The "
                             "self-play binary also defaults to 0.5; passing it explicitly "
                             "puts the value in the generation log instead of leaving it "
                             "to whatever default the binary was built with")
    parser.add_argument("--replay-gens", type=int, default=1)
    parser.add_argument("--train-from-scratch", action="store_true",
                        help="ignore the previous generation's weights (gen 0 always does)")
    parser.add_argument("--elo", default=str(REPO / "training" / "elo.py"),
                        help="ELO rating script (GPU round robin)")
    parser.add_argument("--elo-every", type=int, default=1,
                        help="rate the model pool every N generations (0 = never)")
    parser.add_argument("--elo-games", type=int, default=30, help="games per pair")
    parser.add_argument("--elo-visits", type=int, default=0, help="0 = same as --visits")
    parser.add_argument("--elo-pool", type=int, default=5, help="models in the rating pool")
    parser.add_argument("--elo-bootstrap", type=int, default=120)
    parser.add_argument("--plateau-generations", type=int, default=10,
                        help="fixed-reference evaluations without progress before a review (0 disables)")
    parser.add_argument("--plateau-margin", type=float, default=20.0,
                        help="Elo improvement against the fixed reference that resets the review count")
    parser.add_argument("--capacity-ladder", default="b4c32,b6c48,b6c64,b8c96")
    parser.add_argument("--promotion-games", type=int, default=0,
                        help="deprecated alias for --arena-games")
    parser.add_argument("--max-hours", type=float, default=0.0,
                        help="stop starting new generations once this much wall time has "
                             "been used (0 = no limit). The generation in progress always "
                             "finishes, so the run never ends with a half-written model")
    parser.add_argument("--promotion-threshold", type=float, default=0.55)
    parser.add_argument("--max-cell-ratio", type=float, default=0.90,
                        help="fail if the target's cells are as uninformative as uniform")
    parser.add_argument("--max-entropy-ratio", type=float, default=0.97,
                        help="fail a generation if target entropy exceeds this fraction of uniform")
    parser.add_argument("--min-max-prob-ratio", type=float, default=2.0,
                        help="fail a generation if the target peak is below this multiple of uniform")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--selfplay-gpu", default=str(DEFAULT_SELFPLAY_GPU))
    parser.add_argument("--trainer", default=str(DEFAULT_TRAINER))
    parser.add_argument("--python", default=sys.executable)
    # KataGo convention: b{blocks}c{channels}-s{steps}-d{data}.  Steps are the
    # cumulative optimizer steps, data the cumulative self-play positions.  The
    # rule set is NOT in the file name: it is a byte in the model header and the
    # run directory already separates the two rule sets.
    parser.add_argument("--attention-blocks", type=int, default=0,
                        help="attention blocks in the trunk; >0 switches to the nbt name form")
    parser.add_argument("--name-template", default=None,
                        help=f"default: {NAME_TEMPLATE_RESNET}, or {NAME_TEMPLATE_NBT} "
                             f"when --attention-blocks is set")
    args = parser.parse_args(argv)
    if args.arch == "nbtft" and args.attention_blocks == 0:
        # The naming counts attention blocks; for an nbtft trunk that is in the
        # block sequence, not a separate flag, so derive it rather than making
        # the caller repeat itself (and drift when the trunk changes).
        import arch_nbtft
        trunk = tuple(args.trunk.split(",")) if args.trunk else arch_nbtft.TRUNK
        args.attention_blocks = sum(1 for block in trunk if block.strip() == "tf")
    if args.name_template is None:
        args.name_template = default_name_template(args.attention_blocks)
    args.selfplay_gpu = str(resolve_binary(args.selfplay_gpu))
    args.trainer = str(resolve_binary(args.trainer))
    if not args.run_name:
        # One directory per run, always named the same way: b4c32-nopass-20261124,
        # or tf2-b4c128-nopass-20261202 once the trunk has attention blocks.
        # The architecture and rule set say what the run *is*; the date keeps two
        # runs of the same shape apart.  Nothing else belongs in the name.
        prefix = (f"tf{args.attention_blocks}-b{args.blocks}c{args.channels}"
                  if args.attention_blocks else f"b{args.blocks}c{args.channels}")
        args.run_name = f"{prefix}-{args.ruleset}-{time.strftime('%Y%m%d')}"
    if args.komi is None:
        # Measured, not guessed.  classic -0.5 (Red 52% at 0 on the 3080 run).
        # blocking +1.26 (avalue.py: A* = +1.26, SE 0.22, 192 visits).
        # nopass +0.5: its own calibration (2026-11-24) gives A* = +0.55 +- 0.17
        # with an A-blind model at 64 visits and +0.28 +- 0.36 with the A-aware
        # b6c96 at 1024 visits; 0.5 is the half-integer inside both intervals and
        # half-integers cannot draw, so it is the fair, draw-free choice.
        args.komi = KOMI_BY_RULESET[args.ruleset]
    if args.a_anchor is None:
        # The A the net is told about and the A the games are scored with have to
        # be the same number, otherwise the feature is a lie for every position.
        args.a_anchor = args.komi
    if args.promotion_games:
        args.arena_games = args.promotion_games

    reference = None
    if args.arena_reference:
        path = Path(args.arena_reference)
        if not path.is_file():
            raise SystemExit(f"--arena-reference does not exist: {path}")
        reference = {
            "name": path.stem, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "ruleset": args.ruleset, "komi": args.komi, "visits": args.arena_visits or args.visits,
            # Keep evaluation openings fixed and disjoint from the self-play seed stream.
            "seed": args.seed + 31337, "opening": args.opening, "games": args.arena_games,
        }
        if args.init_model and Path(args.init_model).resolve() == path.resolve():
            reference["start_elo"] = 0.0

    if args.generations < 1:
        raise SystemExit("--generations must be >= 1")
    if args.init_model and not args.init_data:
        # Weights-only continuation: generation 0 self-plays with the init model and
        # trains on that, instead of replaying old shards.  That is what "keep the
        # good model" means after the shard cleanup -- the old shards are gone.
        pass
    if args.init_model and not Path(args.init_model).exists():
        raise SystemExit(f"--init-model does not exist: {args.init_model}")
    if not args.init_model and not args.train_from_scratch and not args.plan and not args.resume:
        # 库里已经有能用的模型时不再从随机权重起步：那会把 s/d 清零，也扔掉已经
        # 训出来的棋力。要继续练就给它 --init-model；真要重来就明说。
        best = best_available_model()
        if best is not None:
            raise SystemExit(
                "generation 0 would start from a random net while models exist.\n"
                f"  continue from the best one:  --init-model {best}\n"
                "  or say so explicitly:         --train-from-scratch")
    if args.oneply_gens < 0:
        raise SystemExit("--oneply-gens must be >= 0")
    if not Path(args.selfplay_gpu).exists() and not args.dry_run:
        raise SystemExit(f"missing self-play binary: {args.selfplay_gpu}")

    run_dir = (
        Path(args.run_dir) if args.run_dir
        else REPO / "runs" / "training" / args.run_name
    )
    models_dir = run_dir / "models"
    if args.plan:
        (run_dir / "logs").mkdir(parents=True, exist_ok=True)
        # A random net is enough to measure the forward pass.  It is not a model:
        # keep it out of models/ so it never shows up in the engine's model menu.
        probe = run_dir / "probe.bin"
        if not probe.exists():
            probe_cmd = [
                args.python, str(args.trainer), "--init-only", "--out", str(probe),
                "--channels", str(args.channels), "--blocks", str(args.blocks),
                "--input-planes", str(args.input_planes),
            ]
            if args.a_cond:
                probe_cmd += ["--a-cond", "--a-anchor", str(args.a_anchor)]
            run_command(probe_cmd, run_dir / "logs" / "probe.log")
        evals = bench(run_dir, args.selfplay_gpu, probe, args.chunk)
        plan = Plan(evals)
        print(f"\nmeasured forward throughput: {evals:,.0f} evals/s "
              f"({args.blocks} blocks x {args.channels} channels)\n")
        print(f"{'stage':28s} {'work':38s} {'cost':>10s}")
        for name, work, cost in plan.describe(args):
            print(f"{name:28s} {work:38s} {cost:>10s}")
        print()
        return 0

    # run_generation.sh creates the run directory to hold pipeline.log before the
    # pipeline starts, so "the directory exists" is not "a run exists".  Only refuse
    # when something was actually written: a manifest or a generation directory.
    if run_dir.exists() and not (args.resume or args.force):
        written = (run_dir / "manifest.json").exists() or any(run_dir.glob("gen_*"))
        if written:
            raise SystemExit(f"run directory exists: {run_dir} (use --resume or --force)")
    run_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    manifest = read_manifest(manifest_path) if args.resume else {"generations": []}
    if args.resume and manifest.get("config"):
        old = manifest["config"]
        for key in ("channels", "blocks", "input_planes"):
            if int(old.get(key, -1)) != int(getattr(args, key)):
                raise SystemExit(
                    f"resume shape mismatch: run used {key}={old.get(key)}, "
                    f"current {key}={getattr(args, key)}"
                )
        # A v3 model and a v4 model are different formats: resuming a run with a
        # different --a-cond would warm start a 22-wide head from a 24-wide file.
        if bool(old.get("a_cond", False)) != bool(args.a_cond):
            raise SystemExit(
                f"resume mismatch: run used a_cond={old.get('a_cond')}, "
                f"current a_cond={args.a_cond}"
            )
        # Generation 0 already happened: a different warm start would describe a
        # run that was never made.
        if str(old.get("init_model", "")) != str(args.init_model):
            raise SystemExit(
                f"resume mismatch: run started from {old.get('init_model') or 'a random net'}, "
                f"current --init-model is {args.init_model or 'a random net'}"
            )
    manifest["config"] = vars(args)
    manifest["started"] = manifest.get("started", now())
    manifest["updated"] = now()
    write_json(manifest_path, manifest)

    completed = {int(item["gen"]): item for item in manifest["generations"] if "gen" in item}
    # Counters are cumulative over the whole lineage, not over this process: a model
    # that continues another one keeps counting up, because "s" and "d" are how much
    # training the weights have seen.  Restarting them at zero renames the same
    # weights to a smaller number and makes two different models look comparable.
    base_steps, base_data = lineage_start(args.init_model)
    cumulative_steps = base_steps + sum(
        int(item.get("optimizer_steps", 0)) for item in manifest["generations"])
    cumulative_data = base_data + sum(
        int(item.get("selfplay_samples", 0)) for item in manifest["generations"])
    previous_model = None
    # Models produced by this process, by generation.  The ELO pool used to read
    # `completed` (the manifest as it was at start-up), so a fresh run reached the
    # ELO stage with one model and died with "need at least two --models".
    produced = {}
    # Wall-clock budget.  A rented box is a fixed window: the run has to stop
    # *between* generations, never inside one, or the last model is half written
    # and the shards are wasted.  `--max-hours` is therefore checked here, with an
    # estimate taken from the generations actually observed on this machine.
    run_started = time.time()
    gen_seconds: list[float] = []
    for gen in range(args.generations):
        gen_dir = run_dir / f"gen_{gen:03d}"
        gen_dir.mkdir(parents=True, exist_ok=True)

        if args.resume and gen in completed:
            # The manifest records the canonical file name, so resuming does not
            # depend on a second (gen_XXX) copy existing.
            record = completed[gen]
            previous_model = record.get("named_model") or record.get("final_model")
            log(f"generation {gen}: already complete, skipping")
            continue

        if args.max_hours > 0 and gen_seconds:
            elapsed = time.time() - run_started
            remaining = args.max_hours * 3600.0 - elapsed
            # 15% of slack: the next generation may be slower than the worst so far
            # (a longer endgame, a busier box), and stopping one generation early is
            # cheap while overrunning the rental is not.
            estimate = max(gen_seconds) * 1.15
            if deadline_exceeded(remaining, gen_seconds):
                log(f"deadline: {remaining / 60.0:.0f} min left, next generation needs "
                    f"~{estimate / 60.0:.0f} min -- stopping before generation {gen}")
                manifest["stopped_early"] = {
                    "reason": "max-hours",
                    "generation": gen,
                    "elapsed_minutes": round(elapsed / 60.0, 1),
                    "max_hours": args.max_hours,
                }
                break

        gen_started = time.time()
        if gen == 0 and args.init_model:
            # 接着已有的模型练：有旧分片就重训它们（warm），没有就让这个模型自对弈
            # 出新分片（selfplay）。两条路都不从随机权重开始，计数器也接着它的 s/d。
            previous_model = args.init_model
            mode = "warm" if args.init_data else "selfplay"
        elif gen == 0:
            mode = "random"
        elif gen <= args.oneply_gens:
            mode = "oneply"
        else:
            mode = "selfplay"
        if mode not in ("random", "warm") and (
            previous_model is None or (not Path(previous_model).exists() and not args.dry_run)
        ):
            raise RuntimeError(f"generation {gen}: no model to generate {mode} data with")

        log(f"===== generation {gen}/{args.generations - 1} ({mode}) =====")
        if mode == "warm":
            shards = expand_shards(args.init_data)
            samples = sum(shard_stats(path) for path in shards) if not args.dry_run else 0
            stats = None
            target_record = None
            log(f"generation {gen}: warm start from {args.init_model} on "
                f"{len(shards)} existing shard(s)")
        else:
            shard, samples, stats = generate(args, gen_dir, gen, mode, previous_model)
            target_record = check_targets(args, gen, mode, samples, stats)
            shards = replay_shards(run_dir, gen, args.replay_gens) or [shard]
            if args.dry_run:
                shards = [shard]
            # A warm start has no self-play shard of its own, so the data it
            # trained on would leave the replay window immediately.  Keep it for
            # as long as the window would have kept generation 0.
            if args.init_model and args.init_data and gen <= args.replay_gens:
                shards = expand_shards(args.init_data) + shards
        log(f"generation {gen}: training on {len(shards)} shard(s)")

        if mode == "warm":
            candidate, summary = train(args, gen_dir, gen, shards, args.init_model)
        else:
            # Generation 0 of a continued run still starts from the init weights;
            # every later generation starts from the model it just produced.
            weights_from = args.init_model if (gen == 0 and args.init_model) else (
                None if gen == 0 else previous_model)
            candidate, summary = train(args, gen_dir, gen, shards, weights_from)
        train_samples = sum(shard_stats(path) for path in shards)
        steps_per_epoch = max(
            1, (int(train_samples * (1.0 - args.val)) + args.batch - 1) // args.batch
        )
        optimizer_steps = steps_per_epoch * args.epochs
        cumulative_steps += optimizer_steps
        # A warm start trains on data the init model already counted, so gen 0 adds
        # steps but not samples.  Counting them again is how `d` stopped matching
        # the number of positions the weights had actually seen.
        if mode != "warm":
            cumulative_data += samples

        record = {
            "gen": gen,
            "mode": mode,
            "play_model": str(previous_model) if previous_model else "",
            "selfplay_samples": samples,
            "target_stats": target_record,
            "optimizer_steps": optimizer_steps,
            "cumulative_steps": cumulative_steps,
            "cumulative_data": cumulative_data,
            "train_summary": summary.get("last", {}),
            # The trainer measures the warm start on this generation's held-out
            # positions before it trains.  If the candidate cannot beat that, the
            # generation is a regression in the only number the trainer can see --
            # say it here, because the arena only reports the score and a 60-game
            # score cannot distinguish -53 Elo from noise.
            "train_baseline": summary.get("baseline_val_loss"),
            "val_improved": summary.get("val_improved"),
            "candidate": str(candidate),
            "finished": now(),
        }

        # The chain always advances to this generation's model: generation N+1
        # must play with generation N and train on that data (sequential
        # training).  Keeping an older "best" model would freeze the data
        # distribution and waste generations -- which is exactly what happened in
        # the 3080 run, where gen3..gen6 all played with gen2's weights.
        record["chained_from"] = str(previous_model) if previous_model else ""
        if reference:
            record["arena"] = arena(args, gen_dir, gen, candidate, args.arena_reference,
                                    name_b=reference["name"], reference=reference)
        elif gen == 0 and mode == "warm":
            # A warm start is measurable: it must not be worse than what it
            # started from, or the fine-tune threw the old model away.
            record["arena"] = arena(args, gen_dir, gen, candidate, args.init_model,
                                    name_b="warm_start")
        elif gen == 0 and args.init_model:
            # A continued run's first generation is not a bootstrap: it plays with
            # the init weights and trains on those games, so "did generation 0
            # improve on what we started from" is a real question and the only
            # point that is measured against the outside of this run.
            record["arena"] = arena(args, gen_dir, gen, candidate, args.init_model,
                                    name_b="start")
        elif gen == 0 or previous_model is None:
            record["arena"] = {"note": "bootstrap generation; nothing to compare against"}
        else:
            record["arena"] = arena(args, gen_dir, gen, candidate, previous_model)
        if record.get("val_improved") is False:
            log(f"generation {gen}: WARNING val did not beat the warm start "
                f"({record.get('train_baseline')} -> {summary.get('best_val_loss')}); "
                f"the chain advances anyway (sequential training), but this generation "
                f"is a regression on its own data")
        record["continues_training_chain"] = True
        # `model_filename` rather than a shadowing local: the record key stays
        # `model_name`, which is what every manifest reader looks for.
        name = model_filename(args.name_template, args.blocks, args.channels,
                              cumulative_steps, cumulative_data, args.attention_blocks)
        record["model_name"] = name
        final_model = models_dir / f"{name}.bin"
        record["final_model"] = str(final_model)
        if not args.dry_run:
            # Move, not copy: one model file per generation, under the name that
            # says what it is.  A copy left behind as gen_XXX/candidate.bin is a
            # second, differently named file holding the same weights.
            shutil.move(str(candidate), str(final_model))
            record["candidate"] = str(final_model)
            log(f"generation {gen}: model {final_model.name}")

        if not args.dry_run:
            produced[gen] = final_model
        if args.elo_every and gen >= 1 and not args.dry_run and (
            gen % args.elo_every == 0 or gen == args.generations - 1
        ):
            pool = []
            for g in range(gen, -1, -1):
                if g == gen:
                    pool.append(final_model)
                    continue
                if g in produced:
                    pool.append(produced[g])
                    continue
                earlier = completed.get(g)
                if not earlier:
                    continue
                named = earlier.get("named_model") or earlier.get("final_model")
                if named:
                    pool.append(Path(named))
            pool = [p for p in pool if p.exists()][: max(2, args.elo_pool)]
            pool.reverse()
            labels = [f"gen_{g:03d}" for g in range(gen - len(pool) + 1, gen + 1)]
            elo = stage_elo(args, run_dir, gen, pool, labels)
            if elo:
                record["elo"] = elo
                best = max(elo["elo"].items(), key=lambda kv: kv[1])
                record["elo_best"] = best[0]
                manifest["elo_best"] = best[0]

        plateau = plateau_report([*manifest["generations"], record], args)
        if plateau:
            record["plateau"] = plateau
            if plateau["review"]:
                manifest["plateau_review"] = plateau
                log(f"generation {gen}: {plateau['generations_without_progress']} comparable "
                    "evaluations without a new Elo high. Review training, data and architecture.")
        if not plateau or not plateau["review"]:
            manifest.pop("plateau_review", None)

        manifest["generations"] = [item for item in manifest["generations"] if item.get("gen") != gen]
        manifest["generations"].append(record)
        manifest["generations"].sort(key=lambda item: item.get("gen", -1))
        manifest["updated"] = now()
        # A dry run trains nothing, so writing the record would hand the next
        # --resume a generation that points at a model file that does not exist.
        if not args.dry_run:
            write_json(manifest_path, manifest)
        previous_model = final_model
        gen_seconds.append(time.time() - gen_started)

        if summary:
            last = summary.get("last", {})
            log(
                f"generation {gen}: val={summary.get('best_val_loss')} "
                f"policy={last.get('val_policy')} value={last.get('val_value')} "
                f"top1={last.get('top1')} mae={last.get('value_mae')}"
            )

    manifest["finished"] = now()
    manifest["updated"] = now()
    write_json(manifest_path, manifest)
    log(f"done: {run_dir}")
    if produced:
        last_gen = max(produced)
        log(f"last model: {produced[last_gen]} (generation {last_gen})")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(130)
