#!/usr/bin/env python3
"""Size a generation run to a wall-clock window.

The failure this exists to prevent: a run that is sized by "how many games did I
feel like" instead of by the box, so ten rented hours end up training a 1M
parameter network on a few hundred games.  The window decides how many
generations fit, never the other way round.

What it deliberately does *not* do any more is give a bigger network more passes
over the same data; see `EPOCHS_PER_GENERATION`.

Inputs are measured, not assumed: `run_session.sh` probes the self-play rate with
the real model and visits, and passes the training rate it observes on the same
box.  Everything here is arithmetic plus a printout, so it can be checked without
a GPU (`--self-test`).
"""
import argparse
import json
import math

POSITIONS_PER_GAME = 52      # measured: 36,399 positions / 700 games
SELF_PLAY_SHARE = 1.0        # games/s already covers the whole self-play pass
ARENA_SEARCH_FACTOR = 0.8    # a match searches both sides: a bit slower per game
# Passes over the generation's data.  Fixed, not scaled with the parameter count.
#
# The old rule was "a bigger model needs more gradient steps", scaled as
# `10000 * params / 1.03` and clamped at 60.  For b10c128 that asked for 152
# passes, produced 60, and the run finished 62 Elo *below* where it started.
# The arms measured the same shard at 8 / 28 / 60 passes (2026-11-27,
# docs/reports/B10C128_RECIPE.zh-CN.md): 8 and 28 pass, 60 loses 32 Elo, and on
# a weaker teacher's data 28 loses 95.  A 3M model at this data volume wants
# more *data* per generation, never more passes over the same data, so the
# parameter count no longer enters this number.
#
# Lowered 28 -> 8 on 2026-12-01 after reading the per-epoch curves: in every
# generation of b6c96-nopass-20261129a the validation loss is at its best at
# epoch 1 and rises monotonically afterwards, while val_value (measured at the A
# the engine actually plays) degrades from 0.166 to 0.195 over 28 passes.  The
# extra passes only memorise the shard, and the arms already measured 8 as tying
# 28, so that wall clock belongs to more games instead.
EPOCHS_PER_GENERATION = 8


def steps_per_generation(positions, epochs, batch=512, train_share=0.94):
    return int(positions * train_share / batch * epochs)


def deadline_exceeded(remaining_seconds, gen_seconds, slack=1.15):
    """True when the next generation no longer fits in what is left of the window.

    The generation in progress always finishes; this only decides whether to
    *start* another one.  Without an observed generation there is no estimate, so
    the answer is "keep going" -- a run must always produce at least one model.
    """
    if not gen_seconds:
        return False
    return remaining_seconds < max(gen_seconds) * slack


def plan(rate_games_per_s, hours, params_millions=1.03, visits=1024,
         arena_games=100, setup_minutes=15, tail_minutes=12,
         min_gens=1, max_gens=16, min_games=3900, max_games=6000,
         train_rate=20000.0, batch=512, replay_gens=2):
    """Return a plan dict; raises ValueError when the window fits nothing."""
    if rate_games_per_s <= 0:
        raise ValueError("self-play rate must be positive")
    usable = hours * 3600.0 - setup_minutes * 60.0 - tail_minutes * 60.0
    if usable <= 600.0:
        raise ValueError("the window has under ten minutes of usable time")

    arena_rate = rate_games_per_s * ARENA_SEARCH_FACTOR
    arena_seconds = arena_games / arena_rate
    epochs = EPOCHS_PER_GENERATION

    def size_for(gens):
        budget = usable / gens
        # A generation trains on the shards still inside the replay window, not
        # only on the one it just produced.  Ignoring that understates the
        # training pass by up to `replay_gens` times and puts the run over the
        # clock; the first generation has nothing to replay, so the average over
        # the run is used.
        train_factor = 1.0 + (replay_gens - 1) * max(0, gens - 1) / max(1, gens)
        games = 0.0
        for _ in range(4):
            seconds_per_game = 1.0 / rate_games_per_s
            train_per_game = POSITIONS_PER_GAME * epochs * train_factor / train_rate
            games = (budget - arena_seconds) / (seconds_per_game + train_per_game)
            positions = games * POSITIONS_PER_GAME
        games = int(max(0, games))
        positions = games * POSITIONS_PER_GAME
        steps = steps_per_generation(positions * train_factor, epochs, batch=batch)
        train_seconds = positions * train_factor * epochs / train_rate
        gen_seconds = games / rate_games_per_s + train_seconds + arena_seconds
        return {
            "generations": gens,
            "games_per_generation": games,
            "positions_per_generation": positions,
            "epochs": epochs,
            "optimizer_steps_per_generation": steps,
            "self_play_seconds": int(games / rate_games_per_s),
            "train_seconds": int(train_seconds),
            "train_factor": train_factor,
            "arena_seconds": int(arena_seconds),
            "generation_minutes": gen_seconds / 60.0,
            "total_hours": (setup_minutes * 60.0 + tail_minutes * 60.0
                            + gens * gen_seconds) / 3600.0,
        }

    # Generations are the unit of learning: each one replaces the data with a
    # search run by a better network and adds a step of the ladder.  So spend the
    # window on as many generations as it fits, subject to each one still holding
    # at least `min_games` games -- few hundred games teach nothing.
    #
    # The floor is in *positions*, because that is what the trainer consumes:
    # 3,900 games = 203k positions = the per-generation volume of the only run
    # that gained strength on this shape (b6c96-nopass-20261129a: 196k positions
    # per generation, six generations, +27.8 -> +54.2 Elo at 512 visits).  It used
    # 28 passes over that data; this code now uses 8, so cutting the volume too
    # (the 2,000-game floor that used to live here) would drop the samples seen
    # per generation by 8.8x.  Measured consequence of doing exactly that on the
    # 3080 trial of 2026-12-01: 3 generations x 1,520 games x 8 passes = 0.63M
    # sample-passes per generation, and the arena against the parent model read
    # 0.367 / 0.433 / 0.367 -- no gain, where the 5.5M-pass generations of the
    # 2026-11-29 run gained ~9 Elo each.  A window that cannot hold 3,900 games
    # per generation should run one big generation, not three starved ones.
    # The old rule was "one generation per 90 minutes", which is a description of
    # the last run rather than a reason, and it silently halved the number of
    # model updates when self-play got faster.
    best = size_for(max_gens)
    found = False
    for gens in range(max_gens, min_gens - 1, -1):
        candidate = size_for(gens)
        if candidate["total_hours"] > hours:
            continue
        if candidate["games_per_generation"] < min_games:
            continue
        best = candidate
        found = True
        break
    if not found:
        best = size_for(min_gens)
        raise ValueError(
            f"even {min_gens} generations give only "
            f"{best['games_per_generation']} games each; the window is too short "
            f"for {params_millions:.2f}M parameters at this rate")
    # More than the box can use in one generation: split it into more generations.
    # The split must not push a generation under the floor.  The floor is what makes
    # a generation worth training at all; the ceiling is a preference ("above this,
    # spend the extra time on another model").  When both cannot hold, the floor
    # wins: with MIN_GAMES=4000 / MAX_GAMES=4600 / 0.821 games/s at 10 h the split
    # used to return 6 x 3,789 -- under the floor, and 5% less data per update than
    # the experiment it was sizing.
    while best["games_per_generation"] > max_games and best["generations"] < max_gens:
        split = size_for(best["generations"] + 1)
        if split["games_per_generation"] < min_games:
            break
        best = split
    if best["total_hours"] > hours:
        raise ValueError(f"plan needs {best['total_hours']:.2f} h, window is {hours:.2f} h")

    best.update({
        "rate_games_per_s": rate_games_per_s,
        "hours": hours,
        "visits": visits,
        "params_millions": params_millions,
        "arena_games": arena_games,
        "setup_minutes": setup_minutes,
        "replay_gens": replay_gens,
        "tail_minutes": tail_minutes,
        "total_games": best["games_per_generation"] * best["generations"],
        "total_positions": best["positions_per_generation"] * best["generations"],
        "total_optimizer_steps": (best["optimizer_steps_per_generation"]
                                  * best["generations"]),
    })
    return best


def render(p):
    lines = [
        f"window            {p['hours']:.2f} h  (setup {p['setup_minutes']} min, "
        f"tail {p['tail_minutes']} min)",
        f"self-play rate    {p['rate_games_per_s']:.2f} games/s  ({p['visits']} visits)",
        f"model             {p['params_millions']:.2f} M parameters",
        "",
        f"generations       {p['generations']}",
        f"games / gen       {p['games_per_generation']}",
        f"positions / gen   {p['positions_per_generation']:,}",
        f"epochs            {p['epochs']}  (x{p['train_factor']:.1f} replay shards)",
        f"steps / gen       {p['optimizer_steps_per_generation']:,}",
        f"time / gen        {p['generation_minutes']:.0f} min "
        f"(self-play {p['self_play_seconds'] // 60} min, "
        f"train {p['train_seconds'] // 60} min, arena {p['arena_seconds'] // 60} min)",
        "",
        f"total games       {p['total_games']:,}",
        f"total positions   {p['total_positions']:,}",
        f"total steps       {p['total_optimizer_steps']:,}",
        f"total wall time   {p['total_hours']:.2f} h",
    ]
    return "\n".join(lines)


def self_test():
    p = plan(0.58, 10.0, 1.03, 1024)
    assert p["generations"] >= 4
    assert p["games_per_generation"] >= 2000
    assert p["total_hours"] <= 10.0
    # The guard is about sample presentations, not steps: with fewer passes the
    # same data volume yields fewer steps, so a step count would silently
    # forbid the 8-pass setting that the per-epoch curves argued for.
    assert p["optimizer_steps_per_generation"] * 512 >= 1_400_000
    # A slower box must buy fewer, smaller generations -- never a plan that
    # overruns the window, and never one that drops under the 2,000-game floor:
    # below that it has to refuse instead of quietly producing toy generations.
    slow = plan(0.35, 10.0, 1.03, 1024)
    assert slow["total_hours"] <= 10.0, slow
    assert slow["total_positions"] < p["total_positions"]
    assert slow["games_per_generation"] >= 2000
    # With 8 passes a generation trains in a fraction of the wall clock, so the
    # box that cannot hold the 2,000-game floor is much slower than it used to be.
    try:
        plan(0.05, 10.0, 1.03, 1024)
    except ValueError:
        pass
    else:
        raise AssertionError("a box this slow cannot hold the 2,000-game floor in ten hours")
    # The parameter count must not buy more passes: that is the rule this file
    # used to encode, and it is what took b10c128 from +29 to -32 in one
    # generation.  A bigger network gets the same passes over more data.
    small = plan(0.58, 10.0, 1.03, 1024)
    big = plan(0.58, 30.0, 3.00, 1024)
    assert big["epochs"] == small["epochs"] == EPOCHS_PER_GENERATION
    assert EPOCHS_PER_GENERATION <= 32, "the arms measured 60 passes as destructive"
    # A window too short to do anything useful must fail loudly, not silently
    # produce a 40-game generation.
    try:
        plan(0.58, 1.0, 1.03, 1024)
    except ValueError:
        pass
    else:
        raise AssertionError("a one-hour window should be refused, not fudged")
    print("budget self-test passed")
    print(render(p))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=float, help="measured self-play games/s")
    parser.add_argument("--hours", type=float, default=10.0)
    parser.add_argument("--params", type=float, default=1.03, help="millions of parameters")
    parser.add_argument("--visits", type=int, default=1024)
    parser.add_argument("--arena-games", type=int, default=100)
    parser.add_argument("--setup-minutes", type=float, default=15)
    parser.add_argument("--tail-minutes", type=float, default=12)
    parser.add_argument("--min-gens", type=int, default=1,
                        help="floor on generations; the games floor below is the real "
                             "constraint, and a short window should run one big generation "
                             "instead of several starved ones")
    parser.add_argument("--max-gens", type=int, default=16)
    parser.add_argument("--min-games", type=int, default=3900,
                        help="floor on games per generation (3,900 = 203k positions, "
                             "the volume the strength-gaining 2026-11-29 run used)")
    parser.add_argument("--max-games", type=int, default=6000,
                        help="ceiling on games per generation; above it, add a generation")
    parser.add_argument("--train-rate", type=float, default=20000.0)
    parser.add_argument("--replay-gens", type=int, default=2)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.rate is None:
        parser.error("--rate is required (or use --self-test)")
    p = plan(args.rate, args.hours, args.params, args.visits, args.arena_games,
             args.setup_minutes, args.tail_minutes, args.min_gens, args.max_gens,
             args.min_games, args.max_games, args.train_rate,
             replay_gens=args.replay_gens)
    if args.json:
        print(json.dumps(p, indent=1))
    else:
        print(render(p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
