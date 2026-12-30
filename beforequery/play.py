"""Trace an actual episode, keeping the simulator separate from the reader."""

import argparse
from fractions import Fraction as F
from math import sqrt
from random import Random

from .calibration import Policy, fit
from .streams import _mass

LEFT, RIGHT = 1, -1


def forecast(model: Policy, bit: int, index: int, observations: dict[int, tuple],
             target: int, disclosed: int | None) -> F:
    """Return P(next sign = +1) using only the information available at answer time."""
    if model.reveal == 2:
        if disclosed not in (LEFT, RIGHT):
            raise ValueError("layout required before answering")
        p_left = F(disclosed == LEFT)
    else:
        if disclosed is not None:
            raise ValueError("this reader cannot see the layout")
        q = model.confidence if index < model.width else F(1, 2)
        p_left = q if bit == LEFT else 1 - q
    left, right = observations[LEFT], observations[RIGHT]
    prefix = _mass(left, right, p_left)
    left += (1,) if target == LEFT else ()
    right += (1,) if target == RIGHT else ()
    return _mass(left, right, p_left) / prefix


def play(model: Policy, seed: int, flip=False) -> list[str]:
    """Simulate one record and log the path. A single outcome is noisy."""
    rng = Random(seed)
    layouts = tuple(rng.choice((LEFT, RIGHT)) for _ in range(model.n))
    bit = model.write(layouts) * (-1 if flip else 1)
    index = rng.randrange(model.n)
    hidden = layouts[index]
    del layouts
    bias = {hidden: rng.choice((-1, 1)) / sqrt(2), -hidden: rng.choice((-1, 0, 0, 1))}
    name = {LEFT: "left", RIGHT: "right"}

    def draw(side):
        return 1 if rng.random() < (1 + bias[side]) / 2 else -1

    seen = {side: (draw(side),) for side in (LEFT, RIGHT)}
    trace = [f"Stored sign {bit:+d}. Task {index + 1} of {model.n} selected.",
             f"Free signs: left {seen[LEFT][0]:+d}, right {seen[RIGHT][0]:+d}."]
    first, repeat = model.plan(bit, index)
    seen[first] += (draw(first),)
    disagreement = seen[first][0] != seen[first][1]
    second = first if repeat and disagreement else -first
    trace.append(f"Buy {name[first]}: {seen[first][1]:+d}. "
                 f"{'Disagreement' if disagreement else 'Agreement'}.")
    seen[second] += (draw(second),)
    trace.append(f"Buy {name[second]}: {seen[second][-1]:+d}.")
    disclosure = hidden if model.reveal == 2 else None
    trace.append("Type A: " + (name[disclosure] if disclosure else "undisclosed") + ".")
    target = rng.choice((LEFT, RIGHT))
    prob = forecast(model, bit, index, seen, target, disclosure)
    observed = draw(target)
    loss = 2 * (prob - int(observed == 1)) ** 2
    trace.append(f"Predict {name[target]}: P(+) = {prob} ({float(prob):.5f}).")
    trace.append(f"Observed {observed:+d}. Two-class Brier loss = {float(loss):.5f}.")
    return trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=int, default=3)
    parser.add_argument("--flip", action="store_true")
    args = parser.parse_args()
    for stage in (2, 3):
        policy = fit(29, 128, 7, stage)
        print(f"\nReveal stage {stage}, width {policy.width}")
        print(*play(policy, args.episode, args.flip), sep="\n")
