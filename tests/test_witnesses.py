"""Cross-check each example independently of the printed tables."""

import unittest
from fractions import Fraction as F
from math import sqrt

from beforequery.witnesses import WORDS, context_counts, first_step, reread_costs, signature


class WitnessTests(unittest.TestCase):
    def test_two_layer_collision(self):
        x, y = WORDS
        self.assertEqual((len(x), len(y)), (82, 82))
        self.assertEqual((x[-2], y[-2]), ("B", "A"))
        self.assertEqual(signature(x), signature(y))
        self.assertEqual(sum(signature(x)[1].values()), 1)
        self.assertNotEqual(signature(x[:-1]), signature(y[:-1]))
        self.assertEqual(signature(x + "BA"), signature(y + "BA"))

    def test_labels_keep_token_and_prefix_frequency(self):
        last, counts = signature("ABA")
        self.assertEqual(last, ("A", F(2, 3)))
        self.assertEqual(counts, {("A", 1): F(1, 3), ("B", F(1, 2)): F(1, 3), last: F(1, 3)})

    def test_changing_starting_state(self):
        for n in range(1, 6):
            self.assertEqual(context_counts(n), (n, n**n))

    def test_equal_width_different_joint_costs(self):
        low, high = F(1, 2), F(3, 4)
        self.assertEqual(reread_costs(F(1, 4), high), (low, low, high))
        self.assertEqual(reread_costs(0, low), (low, high, high))

    def test_pair_formula_on_grid(self):
        for i in range(13):
            for j in range(i, 13):
                a, b = F(i, 12), F(j, 12)
                single, pair, sequential = reread_costs(a, b)
                self.assertEqual(single, b - a)
                self.assertEqual(pair, single * (1 + abs(a + b - 1)))
                self.assertLessEqual(single, pair)
                self.assertLessEqual(pair, sequential)

    def test_one_step_rotation(self):
        r = 1 / sqrt(2)
        original = first_step((1, 1, 0))
        rotated = first_step((1, r, r))
        for a, b in zip(original[:2], rotated[:2]):
            self.assertAlmostEqual(a, b, places=14)
        self.assertAlmostEqual(original[1], 0.6783851411, places=9)
        self.assertAlmostEqual(original[2], 0.6672441316, places=9)
        self.assertAlmostEqual(rotated[2], 0.6658336680, places=9)


if __name__ == "__main__":
    unittest.main()
