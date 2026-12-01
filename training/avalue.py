#!/usr/bin/env python3
"""A-value (komi) calibration for a rule set.

`A值` in the Shuyi docs is the balance term added to Red's raw board score:
`T = P + A`.  This tool measures what A makes Red win half the time, using
models trained for that rule set -- equal models on both sides, so the colour
imbalance is the only thing left in the result.

  python training/avalue.py --model runs/training/b4c32-blocking-20261122/models/b4c32-s34760-d470705.bin \
      --ruleset blocking --komis -2,-1,0,1 --games 300 --visits 256 --json out.json

Each komi runs `shuyi_selfplay_gpu --mode match` with the same model on both
sides and colour-alternating games, then reads the per-game CSV to get Red's
win rate.  A* is fitted by logistic regression on (komi -> Red win), so the
answer is not limited to the probed values.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evalconfig import EVAL_VISITS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]  # repo root (training/..)


def fit_margin(points):
    """Weighted linear fit of Red's mean margin on komi: E[T|A] = b0 + b1*A.

    The second reading of the same games.  A win/loss column only keeps the sign
    of `T = raw + A`; the margin keeps the distance, so this fit can say "A=0.5 is
    0.4 points too generous" where the win-rate fit at the same sample size can
    only say "somewhere near 0.5".

    `komi` is added to Red's raw score, so a game that ignored komi would move
    Red's margin by exactly +1 per point of A: the slope is near +1 and A* is the
    A that pays off Red's raw deficit.  Returns (A*, slope, se(A*), intercept) or
    None when the margins are missing or degenerate.
    """
    rows = [point for point in points
            if point.get("margin_mean") is not None and point.get("margin_se")]
    if len(rows) < 2:
        return None
    sw = swx = swy = swxx = swxy = 0.0
    for point in rows:
        w = 1.0 / max(point["margin_se"] ** 2, 1e-12)
        komi, mean = point["komi"], point["margin_mean"]
        sw += w
        swx += w * komi
        swy += w * mean
        swxx += w * komi * komi
        swxy += w * komi * mean
    det = sw * swxx - swx * swx
    if abs(det) < 1e-12:
        return None
    b0 = (swxx * swy - swx * swxy) / det
    b1 = (sw * swxy - swx * swy) / det
    if abs(b1) < 1e-9:
        return None
    var_b0 = swxx / det
    var_b1 = sw / det
    cov = -swx / det
    a_star = -b0 / b1
    # Delta method on b0 + b1*A* = 0, which is the same expression as the ratio.
    var = (var_b0 + a_star * a_star * var_b1 + 2.0 * a_star * cov) / (b1 * b1)
    return a_star, b1, math.sqrt(max(0.0, var)), b0


def _wilson(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def arm_paths(workdir: Path, komi: float) -> tuple[Path, Path]:
    """The per-game CSV and the summary JSON one komi points writes."""
    stem = f"komi_{komi:+.2f}".replace("+", "p").replace("-", "m")
    return workdir / f"{stem}.csv", workdir / f"{stem}.json"


def load_arm(csv_path: Path, json_path: Path, komi: float) -> dict:
    """Read one arm's raw data into the record the statistics are computed from.

    Split out of `play_one` so the same numbers can be recomputed from a retrieved
    directory without replaying the games: the raw CSV is the artifact, the
    summary is a view of it.
    """
    red_wins = 0.0
    games = 0
    margins = []
    with csv_path.open() as handle:
        for row in csv.DictReader(handle):
            result = int(row["result"])
            a_is_red = int(row["a_is_red"]) == 1
            games += 1
            if result == 0:
                # A draw is half a win for Red, matching the Elo convention.
                red_wins += 0.5
            elif (result > 0) == a_is_red:
                red_wins += 1.0
            # Red's margin in points, A included.  Absent on binaries built before
            # the column existed; the score-side statistic then reports nothing
            # rather than guessing it from the win/loss column.
            raw_margin = row.get("red_margin")
            if raw_margin not in (None, ""):
                margins.append(float(raw_margin))
    stat = json.loads(json_path.read_text())
    record = {
        "komi": komi,
        "games": games,
        "red_score": red_wins / games if games else 0.5,
        "a_wins": stat["a_wins"],
        "b_wins": stat["b_wins"],
        "draws": stat["draws"],
        "seconds": stat["seconds"],
        "csv": str(csv_path),
    }
    if margins:
        mean = sum(margins) / len(margins)
        var = sum((value - mean) ** 2 for value in margins) / max(1, len(margins) - 1)
        se = math.sqrt(var / len(margins))
        record.update({
            "margin_mean": mean,
            "margin_sd": math.sqrt(var),
            "margin_se": se,
            "margin_ci_low": mean - 1.96 * se,
            "margin_ci_high": mean + 1.96 * se,
            # Share of games that finished level, which only an integer A allows.
            "margin_zero_share": sum(1 for value in margins if value == 0.0) / len(margins),
        })
    return record


def play_one(binary: Path, model: Path, model_b: Path | None, args, komi: float,
             workdir: Path) -> dict:
    csv_path, json_path = arm_paths(workdir, komi)
    cmd = [
        str(binary), "--mode", "match",
        "--model", str(model), "--name-a", model.stem,
        "--model-b", str(model_b or model), "--name-b", (model_b or model).stem,
        "--ruleset", args.ruleset, "--komi", f"{komi}", "--visits", str(args.visits),
        "--games", str(args.games), "--batch-games", str(args.batch_games),
        "--chunk", str(args.chunk), "--seed", str(args.seed),
        # Independent game groups, each with its own CUDA stream: the same
        # trick that took self-play from 0.47 to 0.85 games/s.
        "--groups", str(args.groups),
        "--csv", str(csv_path), "--json", str(json_path),
    ]
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(proc.stdout[-2000:])
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr[-2000:])
        raise SystemExit(f"match failed at komi {komi} (exit {proc.returncode})")
    return load_arm(csv_path, json_path, komi)


def fit_logistic(points: list[dict]) -> tuple[float, float, float]:
    """Weighted logistic fit of Red's score on komi.

    Returns (A*, slope, se(A*)).  A* is where the fitted curve crosses 0.5;
    `slope` is the log-odds change per point of komi (positive: more komi for
    Red means a higher Red score).
    """
    rows = []
    for point in points:
        n = point["games"]
        w = point["red_score"] * n
        rows.append((point["komi"], w, n))
    total = sum(n for _, _, n in rows)

    def loglik(b0: float, b1: float) -> float:
        total_ll = 0.0
        for komi, w, n in rows:
            z = max(-30.0, min(30.0, b0 + b1 * komi))
            p = 1.0 / (1.0 + math.exp(-z))
            p = min(1 - 1e-9, max(1e-9, p))
            total_ll += w * math.log(p) + (n - w) * math.log(1 - p)
        return total_ll

    # Newton on a two-parameter logistic, with a weak prior that keeps the slope
    # negative and finite even if the probed komis are all on one side.
    b0, b1 = 0.0, 0.4
    for _ in range(200):
        g0 = g1 = 0.0
        h00 = h01 = h11 = 0.0
        for komi, w, n in rows:
            z = max(-30.0, min(30.0, b0 + b1 * komi))
            p = 1.0 / (1.0 + math.exp(-z))
            r = w - n * p
            g0 += r
            g1 += r * komi
            h00 += n * p * (1 - p)
            h01 += n * p * (1 - p) * komi
            h11 += n * p * (1 - p) * komi * komi
        # Prior: b0 ~ N(0, 400), b1 ~ N(0.4, 1.0) expressed as extra curvature.
        g0 -= b0 / 400.0
        g1 -= (b1 - 0.4) / 1.0
        h00 += 1.0 / 400.0
        h11 += 1.0
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        d0 = (h11 * g0 - h01 * g1) / det
        d1 = (-h01 * g0 + h00 * g1) / det
        b0 += d0
        b1 += d1
        if abs(d0) < 1e-12 and abs(d1) < 1e-12:
            break
    # komi is added to Red's raw score, so more komi must mean a higher Red
    # score: p = sigmoid(b0 + b1*K) with b1 > 0, and the crossing is -b0/b1.
    b1 = max(b1, 1e-6)
    a_star = -b0 / b1
    # Standard error of the crossing point by the delta method on the Hessian.
    det = h00 * h11 - h01 * h01
    se = math.sqrt(max(1e-12, (h11 / det) + (a_star * a_star) * (h00 / det))) / abs(b1)
    return a_star, b1, se


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=None,
                    help="model to probe; required unless --self-test")
    ap.add_argument("--model-b", type=Path, default=None,
                    help="optional second model; default is the same model on both sides")
    ap.add_argument("--ruleset", choices=["classic", "blocking", "nopass"], default="nopass")
    ap.add_argument("--komis", default="-2,-1,0,1",
                    help="comma separated A values to probe")
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--visits", type=int, default=EVAL_VISITS,
                    help="fixed budget per move (see training/evalconfig.py)")
    ap.add_argument("--batch-games", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--groups", type=int, default=1,
                    help="concurrent game groups in the match binary")
    ap.add_argument("--workers", type=int, default=1,
                    help="run this many komi points at once (each is a separate process)")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--binary", type=Path,
                    default=REPO / "build" / "shuyi_selfplay_gpu")
    ap.add_argument("--workdir", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true",
                    help="fit a synthetic curve with a known crossing and exit")
    ap.add_argument("--analyze-only", action="store_true",
                    help="read the komi_*.csv/json already in --workdir instead of playing")
    args = ap.parse_args()

    if args.self_test:
        # Guards the sign convention: komi is added to Red's score, so the fit
        # slope must be positive and the crossing must come back negative when
        # Red is the stronger side at komi 0.
        true_b0, true_b1 = 0.1, 0.44
        synthetic = []
        for komi in (-2.0, -1.0, 0.0, 1.0):
            p = 1.0 / (1.0 + math.exp(-(true_b0 + true_b1 * komi)))
            synthetic.append({"komi": komi, "games": 240, "red_score": p})
        a_star, slope, _se = fit_logistic(synthetic)
        expected = -true_b0 / true_b1
        ok = abs(a_star - expected) < 0.01 and slope > 0
        print(f"self-test: A*={a_star:+.3f} (expected {expected:+.3f}) slope={slope:+.3f} "
              f"-> {'PASS' if ok else 'FAIL'}")
        if not ok:
            return 1

        # The margin fit: `komi` is added to Red's raw score, so Red's mean margin
        # moves with A one point for one point when the play is unchanged.  Here
        # Red is 0.8 points down on the raw board, so the fair A is what pays that
        # off: mean margin = -0.8 + A, crossing zero at A = +0.8.
        margin_points = []
        for komi in (0.0, 0.5, 1.0):
            mean = -0.8 + komi
            margin_points.append({"komi": komi, "margin_mean": mean,
                                  "margin_se": 0.05, "games": 400})
        fitted = fit_margin(margin_points)
        if fitted is None:
            print("self-test: margin fit returned nothing -> FAIL")
            return 1
        margin_a, margin_slope, margin_se, _b0 = fitted
        ok_margin = (abs(margin_a - 0.8) < 0.02 and abs(margin_slope - 1.0) < 0.02
                     and margin_se < 0.05)
        print(f"self-test: margin A*={margin_a:+.3f} (expected +0.800) "
              f"slope={margin_slope:+.3f} (expected +1.000) SE={margin_se:.3f} -> "
              f"{'PASS' if ok_margin else 'FAIL'}")
        return 0 if ok_margin else 1

    if args.model is None and not args.analyze_only:
        raise SystemExit("--model is required")
    komis = [float(x) for x in args.komis.split(",") if x.strip()]
    workdir = args.workdir or (REPO / "runs" / "avalue")
    workdir.mkdir(parents=True, exist_ok=True)

    points = []
    if args.analyze_only:
        # The retrieved directory is the input: recompute both views from the
        # per-game CSVs so a number in the report always has its games behind it.
        for komi in komis:
            csv_path, json_path = arm_paths(workdir, komi)
            if not csv_path.exists() or not json_path.exists():
                raise SystemExit(f"missing raw data for A={komi:+.2f}: {csv_path}")
            points.append(load_arm(csv_path, json_path, komi))
    elif args.workers <= 1:
        for komi in komis:
            points.append(play_one(args.binary, args.model, args.model_b, args, komi, workdir))
    else:
        # One process per komi: a single game batch leaves most of the CPU idle,
        # and the GPU is far from saturated at the cheap evaluation budgets.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            points = list(pool.map(
                lambda k: play_one(args.binary, args.model, args.model_b, args, k, workdir),
                komis))
        points.sort(key=lambda point: point["komi"])

    model_name = args.model.name if args.model else f"(from {workdir.name})"
    print("\nA-value probe (%s, %s games per point)" % (model_name, args.games))
    print("  A      Red score   95% CI              W/D/L         mean margin  [95% CI]")
    for point in points:
        low, high = _wilson(point["red_score"] * point["games"], point["games"])
        margin = "   --   "
        if point.get("margin_mean") is not None:
            margin = "  %+6.2f  [%+.2f, %+.2f]" % (point["margin_mean"],
                                                   point["margin_ci_low"],
                                                   point["margin_ci_high"])
        print("  %+5.2f  %.3f       [%.3f, %.3f]      %d/%d/%d    %s"
              % (point["komi"], point["red_score"], low, high,
                 point["a_wins"], point["draws"], point["b_wins"], margin))

    a_star, slope, se = fit_logistic(points)
    if not math.isfinite(a_star) or se > 5.0 or abs(a_star) > 10.0:
        # Three noisy points can leave the slope indistinguishable from zero, and
        # then the crossing is wherever the prior happens to sit -- a fantasy
        # number.  Say so instead of printing it.
        print("\n  win-rate view: no usable crossing (slope %.3f, SE(A*) %.1f): "
              "too few games or too flat a curve" % (slope, se))
        a_star = None
    else:
        print("\n  win-rate view: A* = %+.3f ± %.3f  (slope %.3f log-odds/point)"
              % (a_star, 1.96 * se, slope))
    margin_fit = fit_margin(points)
    margin_a = None
    if margin_fit is None:
        print("  score view:   no margins in the per-game CSV (binary predates the column)")
    else:
        margin_a, margin_slope, margin_se, _intercept = margin_fit
        print("  score view:   A* = %+.3f ± %.3f  (slope %+.3f points/point)"
              % (margin_a, 1.96 * margin_se, margin_slope))

    # What the caller actually has to choose from: the probed values, ranked by
    # distance from balanced.  Both readings are shown side by side; when they
    # disagree the two lines above are the disagreement, not a fudge.
    print("\n  candidates (|win-50%| / |mean margin|):")
    for point in sorted(points, key=lambda p: abs(p["red_score"] - 0.5)):
        gap = "     --  " if point.get("margin_mean") is None else "%+7.2f" % point["margin_mean"]
        print("    A=%+5.2f   win %.3f (%+.1f pp, %d games)   margin %s"
              % (point["komi"], point["red_score"], 100 * (point["red_score"] - 0.5),
                 point["games"], gap))

    best_win = min(points, key=lambda p: abs(p["red_score"] - 0.5))
    print("\n  => %s, %s visits: fairest probed A = %+.2f (win %.1f%%, %d games/point)"
          % (args.ruleset, args.visits, best_win["komi"], 100 * best_win["red_score"],
             best_win["games"]))

    record = {
        "ruleset": args.ruleset,
        "model": str(args.model),
        "model_b": str(args.model_b) if args.model_b else None,
        "visits": args.visits,
        "games_per_point": args.games,
        "points": points,
        "a_star": a_star,
        "slope": slope,
        "a_star_se": se,
        "margin_a_star": margin_a,
        "margin_slope": None if margin_fit is None else margin_fit[1],
        "margin_a_star_se": None if margin_fit is None else margin_fit[2],
        "best_probed": best_win["komi"],
        "created": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
    }
    out = args.json or (workdir / f"avalue-{args.ruleset}.json")
    out.write_text(json.dumps(record, indent=2) + "\n")
    print("wrote " + str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
