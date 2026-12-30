"""Two streams, two adaptive reads, four times to reveal which stream is A.

Each stream draws a fixed bias U. Conditional on U, independent signs have
P(+1) = (1 + U) / 2. A draws ±1/sqrt(2) equally. B draws -1, 0, 1 with
probabilities 1/4, 1/2, 1/4. The two biases are independent given the layout.

Observe one free sign per stream, buy two more signs in sequence, then predict
the next sign of a uniformly chosen stream. Gain is 96 times the reduction
in expected two-class Brier loss relative to buying once per stream.
"""

from fractions import Fraction
from functools import cache, lru_cache
from itertools import combinations, product
from math import prod

Signs = tuple[int, ...]
SIGNS = (-1, 1)


def _prior(p: Fraction) -> Fraction:
    p = Fraction(p)
    if not 0 <= p <= 1:
        raise ValueError("P(left is A) must be in [0, 1]")
    return p


def scores(p: Fraction) -> tuple[Fraction, ...]:
    """Closed-form gains for reveal before, between, after the reads, or never."""
    p = _prior(p)
    q = max(p, 1 - p)
    return (
        Fraction(1),
        (1 + 9 * q) / 10,
        (3 * q - 1) / 2,
        max(Fraction(0), (3 * q**2 - 1) / 2),
    )


@cache
def _likelihood(signs: Signs, kind: str) -> Fraction:
    """Expand E[product(1 + sign * U)] exactly. Odd moments vanish."""
    total = Fraction(1)
    for k in range(2, len(signs) + 1, 2):
        moment = Fraction(1, 2 ** (k // 2)) if kind == "A" else Fraction(1, 2)
        total += moment * sum(prod(group) for group in combinations(signs, k))
    return total / 2 ** len(signs)


def _mass(left: Signs, right: Signs, p: Fraction) -> Fraction:
    """Probability of the observed signs along a fixed sequence of actions."""
    ab = _likelihood(left, "A") * _likelihood(right, "B")
    ba = _likelihood(left, "B") * _likelihood(right, "A")
    return p * ab + (1 - p) * ba


@lru_cache(maxsize=1024)
def _risk(left: Signs, right: Signs, p: Fraction, reveal: int) -> Fraction:
    """Optimal risk multiplied by prefix probability, so branches simply add."""
    paid = len(left) + len(right) - 2
    if paid == reveal:
        # Once informed, the reader can optimize separately for each layout.
        return p * _risk(left, right, Fraction(1), 3) + (1 - p) * _risk(
            left, right, Fraction(0), 3
        )
    if paid == 2:
        mass = _mass(left, right, p)
        plus_left = _mass(left + (1,), right, p)
        plus_right = _mass(left, right + (1,), p)
        # Bayes Brier loss is 2q(1-q). Each target has probability 1/2.
        return sum(x * (mass - x) / mass for x in (plus_left, plus_right))

    buy_left = sum(_risk(left + (x,), right, p, reveal) for x in SIGNS)
    buy_right = sum(_risk(left, right + (x,), p, reveal) for x in SIGNS)
    return min(buy_left, buy_right)


def solve(p: Fraction) -> tuple[Fraction, ...]:
    """Enumerate all outcomes and optimize both actions for each reveal time.

    p is the prior probability that the left stream is A. Reveal times count
    completed paid reads. Time 3 means the layout is never disclosed.
    """
    p = _prior(p)
    gains = []
    for reveal in range(4):
        risk = sum(_risk((x,), (y,), p, reveal) for x, y in product(SIGNS, repeat=2))
        gains.append(96 * (Fraction(1, 3) - risk))
    return tuple(gains)
