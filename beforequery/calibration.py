"""Fit a one-bit writer and a two-read policy from simulated histories.

Only the writer's width and the reader's confidence are fitted. The stream
laws, candidate family and decision problem are given. No benchmark data.
"""

from dataclasses import asdict, dataclass
from fractions import Fraction as F
import json
from random import Random

from .memory import EMPTY, bias
from .streams import scores


def evaluate(p: F, q: F, reveal: int) -> tuple[F, F, F]:
    """Return (G, action gap, report gap), conditional on a covered task.

    The first paid read is on a side that the reader believes is A with
    probability q. Its actual probability p may even be below one half.
    The reference reader knows p and can replan, under the SAME protocol.
    """
    p, q = F(p), F(q)
    if not (0 <= p <= 1 and F(1, 2) <= q <= 1 and reveal in (2, 3)):
        raise ValueError("require p in [0,1], q in [1/2,1], reveal in {2,3}")
    if reveal == 2:
        # Repeat on disagreement, then use the disclosed type at prediction.
        ideal = actual = (3 * p - 1) / 2
    elif 3 * q * q > 1:
        # On a repeat branch the predictive mean is q/2 times the last sign,
        # versus the true p/2 times that sign.
        ideal = (3 * p * p - 1) / 2
        actual = ideal - 3 * (p - q) ** 2 / 2
    else:
        # One extra read per side. No fourth moment enters the prediction.
        actual = ideal = F(0)
    return actual, scores(p)[reveal] - ideal, ideal - actual


@dataclass(frozen=True)
class Policy:
    """Global model parameters, separate from the one bit per new record."""
    n: int
    width: int
    agreements: int
    trials: int
    reveal: int

    def __post_init__(self):
        if any(type(x) is not int for x in asdict(self).values()):
            raise ValueError("integer fields required")
        if not (1 <= self.width <= self.n and self.width % 2 and self.reveal in (2, 3)):
            raise ValueError("invalid width or disclosure time")
        if not (self.trials > 0 and self.trials <= 2 * self.agreements <= 2 * self.trials):
            raise ValueError("invalid agreement counts")

    @property
    def confidence(self) -> F:
        return F(self.agreements, self.trials)

    def write(self, layouts: tuple[int, ...]) -> int:
        """Discard the input after returning the only per-record bit."""
        if len(layouts) != self.n or any(x not in (-1, 1) for x in layouts):
            raise ValueError("expected n signs")
        return 1 if sum(layouts[:self.width]) > 0 else -1

    def plan(self, bit: int, index: int) -> tuple[int, bool]:
        """Return first side (+1 left) and whether to repeat on disagreement.

        The task index is zero-based. On agreement always switch sides.
        Uncovered tasks have the no-memory prior.
        """
        if bit not in (-1, 1) or not 0 <= index < self.n:
            raise ValueError("invalid bit or task")
        q = self.confidence if index < self.width else F(1, 2)
        return (bit if index < self.width else 1), (self.reveal == 2 or 3 * q * q > 1)

    def audit(self, flip: bool = False) -> tuple[F, F, F]:
        """Exact population excess G, action gap, report gap, over all tasks.

        Flip corrupts the bit at deployment. The oracle knows the corruption.
        Uncovered tasks use the no-memory optimum and cancel in all columns.
        """
        p = (1 + bias(self.width)) / 2
        value, a, b = evaluate(1 - p if flip else p, self.confidence, self.reveal)
        return tuple(F(self.width, self.n) * v for v in (value - EMPTY[self.reveal], a, b))

    def dumps(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2)

    @classmethod
    def loads(cls, data: str) -> "Policy":
        return cls(**json.loads(data))


def fit(n: int, rows: int, seed: int, reveal: int) -> Policy:
    """Estimate confidence by pooling votes in each prefix, then pick a width.

    Each synthetic training row reveals all n fair layout signs. The same
    rows train all candidate widths. No population values enter selection.
    """
    if n < 1 or rows < 1 or reveal not in (2, 3):
        raise ValueError("expected n, rows > 0 and reveal in {2,3}")
    rng = Random(seed)
    wins = {k: 0 for k in range(1, n + 1, 2)}
    for _ in range(rows):
        total = 0
        for k in range(1, n + 1):
            total += 2 * rng.getrandbits(1) - 1
            if k % 2:
                wins[k] += (k + abs(total)) // 2
    candidates = [Policy(n, k, w, k * rows, reveal) for k, w in wins.items()]

    def predicted(model: Policy) -> F:
        return model.width * (scores(model.confidence)[reveal] - EMPTY[reveal])

    # Stable ordering breaks exact ties in favor of the smallest width.
    return max(candidates, key=predicted)
