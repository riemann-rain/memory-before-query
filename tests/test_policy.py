"""Evaluate a fixed acquisition policy by summing joint outcome probabilities."""

import unittest
from fractions import Fraction as F
from itertools import product

from beforequery.calibration import evaluate
from beforequery.streams import _likelihood, solve


def _joint(left, right, target, layout):
    """Mass of this observed path followed by a minus or plus at the target."""
    a, b = layout
    return tuple(
        _likelihood(left + ((x,) if target == 0 else ()), a)
        * _likelihood(right + ((x,) if target == 1 else ()), b)
        for x in (-1, 1)
    )


def _mix(ab, ba, prior):
    return tuple(prior * x + (1 - prior) * y for x, y in zip(ab, ba))


def _loss(truth, model):
    # The uniform target probability cancels the factor 2 in binary Brier loss.
    forecast = model[1] / sum(model)
    return truth[0] * forecast**2 + truth[1] * (1 - forecast) ** 2


def _enumerate_policy(p, q, reveal):
    actual = ideal = F(0)
    for x, y, first, second in product((-1, 1), repeat=4):
        left, right = (x, first), (y,)
        if x != first and (reveal == 2 or 3 * q * q > 1):
            left += (second,)
        else:
            right += (second,)
        for target in (0, 1):
            ab = _joint(left, right, target, "AB")
            ba = _joint(left, right, target, "BA")
            if reveal == 2:
                risk = p * _loss(ab, ab) + (1 - p) * _loss(ba, ba)
                actual += risk
                ideal += risk
            else:
                truth = _mix(ab, ba, p)
                actual += _loss(truth, _mix(ab, ba, q))
                ideal += _loss(truth, truth)

    # Keep the fitted actions fixed when giving the reader the true prior.
    gain = 96 * (F(1, 3) - actual)
    ideal_gain = 96 * (F(1, 3) - ideal)
    return gain, solve(p)[reveal] - ideal_gain, ideal_gain - gain


class PolicyTests(unittest.TestCase):
    def test_gain_and_both_gaps_against_joint_law(self):
        low, high = F(577350, 10**6), F(577351, 10**6)
        priors = [F(0), F(1, 20), F(1, 3), F(1, 2), low, high, F(3, 4), F(1)]
        beliefs = [F(1, 2), low, high, F(3, 4), F(1)]
        for p, q, reveal in product(priors, beliefs, (2, 3)):
            with self.subTest(p=p, q=q, reveal=reveal):
                result = evaluate(p, q, reveal)
                self.assertEqual(result, _enumerate_policy(p, q, reveal))
                self.assertTrue(all(isinstance(x, F) for x in result))
                self.assertGreaterEqual(min(result[1:]), 0)


if __name__ == "__main__":
    unittest.main()
