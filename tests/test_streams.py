"""Exact checks for the two-stream decision problem."""

import unittest
from fractions import Fraction as F
from itertools import product

from beforequery.streams import _likelihood, scores, solve


class StreamTests(unittest.TestCase):
    def test_observational_equivalence_ends_at_four(self):
        for length in range(1, 5):
            words = list(product((-1, 1), repeat=length))
            a = [_likelihood(w, "A") for w in words]
            b = [_likelihood(w, "B") for w in words]
            self.assertEqual(sum(a), 1)
            self.assertEqual(sum(b), 1)
            self.assertEqual(a == b, length < 4)
        self.assertEqual(_likelihood((1,) * 4, "A"), F(17, 64))
        self.assertEqual(_likelihood((1,) * 4, "B"), F(9, 32))

    def test_symmetric_prior(self):
        self.assertEqual(solve(F(1, 2)), (F(1), F(11, 20), F(1, 4), F(0)))

    def test_known_layout(self):
        for p in (F(0), F(1)):
            self.assertEqual(solve(p), (F(1),) * 4)

    def test_closed_form_against_enumeration(self):
        # Include points immediately below and above 1/sqrt(3).
        priors = [F(k, 200) for k in range(201)] + [F(577350, 10**6), F(577351, 10**6)]
        for p in priors:
            with self.subTest(p=p):
                result = solve(p)
                self.assertEqual(result, scores(p))
                self.assertTrue(all(isinstance(g, F) for g in result))

    def test_invalid_prior(self):
        for method in (scores, solve):
            for p in (F(-1, 10), F(11, 10)):
                with self.assertRaises(ValueError):
                    method(p)


if __name__ == "__main__":
    unittest.main()
