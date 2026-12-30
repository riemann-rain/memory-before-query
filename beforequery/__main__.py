"""Run from the repository root with Python 3.10+."""

import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from statistics import mean, stdev

from .calibration import Policy, fit
from .memory import advantage, exhaustive
from .streams import solve


def display(numbers):
    return "  ".join(f"{float(x):10.6f}" for x in numbers)


def table(n):
    print("                     early     between      before       never")
    print("Empty (total G) ", display(solve(F(1, 2))))
    print("Net gain above empty for a vote among k signs")
    for k in range(1, n + 1, 2):
        print(f"k={k:<14}", display(advantage(n, k)))


def inspect_model(m):
    print(f"n={m.n}  reveal={m.reveal}  width={m.width}  q={float(m.confidence):.6f}")
    print("                    net G       action      report")
    print("Saved bit   ", display(m.audit()))
    print("Flipped bit ", display(m.audit(flip=True)))
    print("Action and report columns are losses relative to an oracle for this width.")


def sweep(n, rows, seeds):
    if seeds < 2:
        raise ValueError("use at least two training seeds")
    print(f"Tasks: {n}. Each fit uses {rows} rows. Seeds: 0..{seeds - 1}.")
    for reveal, label in ((2, "Before prediction"), (3, "Never")):
        fits = [fit(n, rows, seed, reveal) for seed in range(seeds)]
        clean = [tuple(map(float, m.audit())) for m in fits]
        flipped = [tuple(map(float, m.audit(True))) for m in fits]
        print(label, "width counts", dict(sorted(Counter(m.width for m in fits).items())))
        print("                       net G      action      report")
        print("Clean means    ", display(map(mean, zip(*clean))))
        print("Clean SDs      ", display(map(stdev, zip(*clean))))
        print("Flipped means  ", display(map(mean, zip(*flipped))))
        print("Flipped SDs    ", display(map(stdev, zip(*flipped))))
        best = max(advantage(n, k)[reveal] for k in range(1, n + 1, 2))
        print("Oracle net G within odd widths:", f"{float(best):.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd")
    for name in ("table", "fit", "sweep"):
        sub = commands.add_parser(name)
        sub.add_argument("--tasks", type=int, default=29)
        if name != "table":
            sub.add_argument("--rows", type=int, default=128)
        if name == "fit":
            sub.add_argument("--seed", type=int, default=7)
            sub.add_argument("--reveal", choices=("before", "never"), default="never")
            sub.add_argument("--save", type=Path, help="write a NEW JSON file")
        if name == "sweep":
            sub.add_argument("--seeds", type=int, default=32)
    commands.add_parser("replay").add_argument("path", type=Path)
    commands.add_parser("exact", help="enumerate all one-bit maps up to n=4")
    args = parser.parse_args()
    try:
        if args.cmd in (None, "table"):
            n = getattr(args, "tasks", 29)
            if n < 1:
                raise ValueError("number of tasks must be positive")
            table(n)
        elif args.cmd == "exact":
            for n in range(1, 5):
                print(f"n={n}   best net G (number of maps up to label swap)")
                print("  ".join(f"{v} ({c})" for v, c in exhaustive(n)))
        elif args.cmd == "replay":
            inspect_model(Policy.loads(args.path.read_text(encoding="utf-8")))
        elif args.cmd == "sweep":
            sweep(args.tasks, args.rows, args.seeds)
        else:
            m = fit(args.tasks, args.rows, args.seed, 2 if args.reveal == "before" else 3)
            if args.save:
                with args.save.open("x", encoding="utf-8") as f:
                    f.write(m.dumps() + "\n")
            inspect_model(m)
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
