"""Four small examples of how a future operation changes what must be kept."""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import exp, sqrt


# Each line holds 41 symbols. The penultimate characters disagree.
WORDS = (
    "AABBBABBBAAAAABBBBBBABBABAAAABBBBBABAAAAA"
    "BBBBBBABAAAAAABBBBBBBABAAAAAAABBBBBBBBABA",
    "AABBBBAABBAAAABBBBBABBBBAAAAABBBBBBAAAAAA"
    "BBBBBBBAAAAAAABBBBBBBBAAAAAAAABBBBBBBBBAA",
)


def signature(word: str):
    """Final label and label frequencies for two causal attention layers.

    Self-attention includes the current token, with no positional encoding
    or special start token. Each first-layer label gives the token and the
    fraction of A's seen so far. Equal labels give equal keys and values.
    """
    if not word or set(word) - {"A", "B"}:
        raise ValueError("Expected a nonempty word over A and B")
    labels = []
    count = 0
    for position, token in enumerate(word, 1):
        count += token == "A"
        labels.append((token, Fraction(count, position)))
    frequencies = Counter(labels)
    return labels[-1], {key: Fraction(n, len(word)) for key, n in frequencies.items()}


def context_counts(size: int = 4) -> tuple[int, int]:
    """Enumerate functions on a small set, with initial state zero.

    A suffix acts only on f(0). A prefix can send zero to any input of f,
    so each row of answers across possible starting states matters.
    """
    if not 1 <= size <= 5:
        raise ValueError("This exhaustive demo supports 1 to 5 states")
    rows = set(product(range(size), repeat=size))
    return len({row[0] for row in rows}), len(rows)


def reread_costs(a: Fraction, b: Fraction) -> tuple[Fraction, Fraction, Fraction]:
    """Minimum chance of revealing p in [a,b] for exact Bernoulli sampling.

    Compare one draw, an independent pair given p, and a pair where draw
    two must also be exact conditional on each prefix with no prior reveal.
    """
    a, b = Fraction(a), Fraction(b)
    if not 0 <= a <= b <= 1:
        raise ValueError("Expected 0 <= a <= b <= 1")
    # For each output, only its minimum probability can be emitted for free.
    # The four path probabilities are monotone or concave on [a,b].
    single_free = (1 - b) + a
    mixed = min(a * (1 - a), b * (1 - b))
    pair_free = (1 - b) ** 2 + 2 * mixed + a**2
    return 1 - single_free, 1 - pair_free, 1 - single_free**2


def first_step(w: tuple[float, float, float]) -> tuple[float, float, float]:
    """Probabilities at input 1, initially and after one SGD or Adam step.

    Use binary cross-entropy for target 0, learning rate 0.1, no decay.
    Adam starts with zero moments and uses bias correction and epsilon 1e-8.
    """
    def scale(v):
        return sqrt(1 + sum(x * x for x in v) / 3)

    def probability(v):
        return 1 / (1 + exp(-v[0] / scale(v)))

    p, s = probability(w), scale(w)
    # The loss derivative with respect to the logit is p for target zero.
    grad = [-p * w[0] * x / (3 * s**3) for x in w]
    grad[0] += p / s
    sgd = [x - 0.1 * g for x, g in zip(w, grad)]
    adam = [x - 0.1 * g / (abs(g) + 1e-8) for x, g in zip(w, grad)]
    return p, probability(sgd), probability(adam)


def main() -> None:
    left, right = WORDS
    print(f"1. Two layers, {len(left)} symbols, no positional encoding")
    print(f"   Equal signatures: {signature(left) == signature(right)}")
    print(f"   Penultimate symbols: {left[-2]} and {right[-2]}")

    fixed, variable = context_counts()
    print("2. Distinct summaries for maps on four states")
    print(f"   Append only: {fixed}   Allow arbitrary prefixes: {variable}")

    print("3. Minimum reread probability")
    print("   Interval       Single   Joint pair   Exact after unread prefix")
    half, quarter = Fraction(1, 2), Fraction(1, 4)
    for a, b in ((quarter, 3 * quarter), (0, half)):
        one, joint, sequential = reread_costs(a, b)
        interval = f"[{a}, {b}]"
        print(f"   {interval:15}{one!s:9}{joint!s:13}{sequential}")

    print("4. One training step after a rotation")
    print("              Initial    SGD        Adam")
    r = 1 / sqrt(2)
    for label, w in (("Original", (1, 1, 0)), ("Rotated", (1, r, r))):
        values = "   ".join(f"{p:.6f}" for p in first_step(w))
        print(f"   {label:11}{values}")


if __name__ == "__main__":
    main()
