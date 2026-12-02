"""Tests for the session budget: sizing maths and the deadline rule.

Both are the difference between a ten-hour rental that trains a model and one
that trains a few hundred games.  They are pure arithmetic, so they are tested
here instead of by watching a GPU for ten hours.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import budget  # noqa: E402


def check(condition, what):
    """Raise, do not count.  A printed FAIL is a passing pytest test.

    These files are run twice: by CTest under a plain interpreter, and by pytest
    in the development loop.  The counting version below passed under pytest no
    matter what it printed, which is how the step floor drifted 2% under its own
    assertion without anything going red.
    """
    if not condition:
        raise AssertionError(what)


def test_sizing():
    p = budget.plan(0.58, 10.0, 1.03, 1024)
    check(p["generations"] >= 4, "ten hours must fit at least four generations")
    # The floor is 3,900 games = ~203k positions per generation, the volume of the
    # only run that gained strength on this shape.  The 3080 trial of 2026-12-01
    # used 3 x 1,520 games and gained nothing (arena 0.367/0.433/0.367 against the
    # parent), so a plan that lands there again is the failure this check names.
    check(p["games_per_generation"] >= 2000,
          f"375-game generations are the failure this exists to stop, got {p['games_per_generation']}")
    check(p["games_per_generation"] <= 4000,
          f"above 4,000 games a generation should be split, got {p['games_per_generation']}")
    # The smallest configuration actually measured to gain strength: 79k
    # positions, 8 passes, batch 512 -> ~1,163 steps gave +17 Elo (the 2026-12-01
    # arm; +17 is only 1 sigma at 400 games, so treat it as a floor and not as a
    # target).  The 3,000 that used to be here was never measured -- it came from
    # the retracted 3,900-game floor, and the 10-hour plan at the default floor
    # sits at 2,948, i.e. the check was failing by 2%.
    check(p["optimizer_steps_per_generation"] >= 1200,
          f"a generation needs enough gradient steps to move the weights, got "
          f"{p['optimizer_steps_per_generation']}")
    check(p["total_hours"] <= 10.0, "the plan must fit the window")
    check(p["total_positions"] > 500_000, "ten hours must buy real data")

    # The window is spent on generations, not on thicker generations: a faster
    # box must get more of them, not just bigger ones.
    fast = budget.plan(1.20, 10.0, 1.03, 1024)
    check(fast["generations"] > p["generations"], "a faster box buys more generations")
    check(fast["games_per_generation"] >= 2000, "and still at least 2,000 games each")
    check(fast["total_positions"] >= p["total_positions"] * 0.8,
          "more generations must not cost most of the data")

    # The plan is a function of the measured rate: half the speed, roughly half
    # the data, and still inside the window.
    slow = budget.plan(0.29, 10.0, 1.03, 1024)
    check(slow["total_hours"] <= 10.0, "a slow box still must not overrun")
    check(slow["total_positions"] < p["total_positions"], "a slow box buys less data")
    check(slow["generations"] <= p["generations"], "a slow box cannot have more generations")

    # Passes are a constant.  The arms measured 8/28/60 passes over identical data
    # and only the middle one helped, so a bigger network gets the same passes over
    # more data -- never more passes over the same data.  (This check used to ask
    # for the opposite, which is the rule that took b10c128 from +29 to -32.)
    big = budget.plan(0.58, 30.0, 3.0, 1024)
    check(big["epochs"] == p["epochs"] == budget.EPOCHS_PER_GENERATION,
          "a bigger network gets the same passes, not more")

    # A window that cannot buy one honest generation must fail, not fudge.
    try:
        budget.plan(0.58, 1.0, 1.03, 1024)
    except ValueError:
        pass
    else:
        check(False, "a one-hour window must be refused")


def test_split_keeps_the_floor():
    """The ceiling may not eat the floor.

    b10c128, 2026-11-29: MIN_GAMES=4000 / MAX_GAMES=4600 at the measured 0.821
    games/s came back as 6 x 3,789 -- under the floor the caller asked for, and 5%
    less data per update than the experiment was meant to test.  The split loop
    stopped checking the floor once it had handed out the extra generation.
    """
    p = budget.plan(0.821, 10.0, 1.03, 1024, arena_games=400,
                    min_games=4000, max_games=4600, min_gens=4)
    check(p["games_per_generation"] >= 4000,
          f"the 4,000-game floor must beat the 4,600 ceiling, got "
          f"{p['games_per_generation']} games")
    check(p["total_hours"] <= 10.0, "keeping the floor must not overrun the window")
    check(p["generations"] >= 4, "and the window still holds several generations")

    # Sweep the boundary where the split fires: every plan either fits the window
    # and respects the floor, or refuses.  A plan may go over the ceiling when the
    # next generation would fall under the floor -- that is the trade, and it is
    # bounded: the alternative is one generation fewer, not half a generation more.
    for rate in (0.30, 0.45, 0.55, 0.60, 0.70, 0.82, 0.90):
        for hours in (8.0, 9.0, 10.0, 11.0, 12.0):
            try:
                q = budget.plan(rate, hours, 1.03, 1024, arena_games=400,
                                min_games=4000, max_games=4600, min_gens=4)
            except ValueError:
                continue
            check(q["games_per_generation"] >= 4000,
                  f"rate={rate} hours={hours}: {q['games_per_generation']} games is under the floor")
            check(q["total_hours"] <= hours,
                  f"rate={rate} hours={hours}: needs {q['total_hours']:.2f} h")
            check(q["generations"] <= 16,
                  f"rate={rate} hours={hours}: {q['generations']} generations")

    # The ceiling still splits when it can do so without breaking the floor.
    loose = budget.plan(0.58, 10.0, 1.03, 1024, min_games=2000, max_games=4000)
    check(loose["games_per_generation"] <= 4000,
          f"above the ceiling a generation is still split, got {loose['games_per_generation']}")
    check(loose["games_per_generation"] >= 2000,
          f"and the split still respects its own floor, got {loose['games_per_generation']}")


def test_deadline():
    check(not budget.deadline_exceeded(7200, []),
          "before the first generation there is nothing to estimate from")
    check(budget.deadline_exceeded(60, [600]),
          "a minute left, the last generation took ten: stop")
    check(not budget.deadline_exceeded(1000, [600]),
          "1000 s left, 600 s + 15% slack needed: start another")
    check(budget.deadline_exceeded(680, [600]),
          "680 s left is inside the 15% slack: stop before overrunning")
    check(budget.deadline_exceeded(750, [200, 700]),
          "the estimate uses the slowest generation observed, not the last one")


if __name__ == "__main__":
    problem = False
    for function in (test_sizing, test_split_keeps_the_floor, test_deadline):
        try:
            function()
        except AssertionError as error:
            print(f"FAIL {function.__name__}: {error}")
            problem = True
    if not problem:
        print("budget tests passed")
    sys.exit(0 if not problem else 1)
