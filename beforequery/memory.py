"""One signed bit written before a uniform task index is known."""

from fractions import Fraction as F
from itertools import product
from math import comb, lcm

from .streams import scores

EMPTY = scores(F(1, 2))


def bias(k: int) -> F:
    """Correlation with any included sign. A vote matters exactly on a tie."""
    if k < 1 or k % 2 == 0:
        raise ValueError("use a positive odd width")
    return F(comb(k - 1, k // 2), 2 ** (k - 1))


def advantage(n: int, k: int) -> tuple[F, ...]:
    """Excess over no memory, for majority of k out of n signs (k=0: empty)."""
    if n < 1 or not 0 <= k <= n:
        raise ValueError("require n >= 1 and 0 <= k <= n")
    if not k:
        return (F(0),) * 4
    values = scores((1 + bias(k)) / 2)
    return tuple(F(k, n) * (v - u) for v, u in zip(values, EMPTY))


def exhaustive(n: int) -> tuple[tuple[F, int], ...]:
    """Best excess and multiplicity among all binary maps, up to label swap.

    Only tiny n. A cell with s words and absolute column sum a has posterior
    (s+a)/(2s) after orienting the more likely stream to the left.
    """
    if not 1 <= n <= 4:
        raise ValueError("exhaustive search is limited to n=1..4")
    words = list(product((-1, 1), repeat=n))
    size = len(words)
    # Tabulate weighted cell scores as integers on a common denominator.
    scale = 40 * lcm(*range(1, size + 1))
    table = {(0, 0): (0,) * 4}
    for s in range(1, size + 1):
        for a in range(s + 1):
            values = scores(F(s + a, 2 * s))
            table[s, a] = tuple(int(scale * s * (v - u)) for v, u in zip(values, EMPTY))

    best, counts = [-1] * 4, [0] * 4
    # Gray order changes just one word at a time. Keep word 0 out.
    previous = s = 0
    columns = [0] * n
    for step in range(1 << (size - 1)):
        code = step ^ (step >> 1)
        if step:
            bit = code ^ previous
            sign = 1 if code & bit else -1
            s += sign
            word = words[bit.bit_length()]
            for i, x in enumerate(word):
                columns[i] += sign * x
        previous = code
        totals = [0] * 4
        for x in columns:
            a = abs(x)
            left, right = table[s, a], table[size - s, a]
            for j in range(4):
                totals[j] += left[j] + right[j]
        for j, total in enumerate(totals):
            if total > best[j]:
                best[j], counts[j] = total, 1
            elif total == best[j]:
                counts[j] += 1
    return tuple((F(x, scale * size * n), c) for x, c in zip(best, counts))
