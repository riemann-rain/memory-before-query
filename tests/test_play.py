from fractions import Fraction as F
import unittest

from beforequery.calibration import Policy
from beforequery.play import LEFT, RIGHT, forecast, play


class EpisodeTests(unittest.TestCase):
    def test_repeat(self):
        obs = {LEFT: (1, -1, 1), RIGHT: (-1,)}
        before = Policy(3, 3, 3, 4, 2)
        never = Policy(3, 3, 3, 4, 3)
        self.assertEqual(forecast(before, 1, 0, obs, LEFT, LEFT), F(3, 4))
        self.assertEqual(forecast(before, 1, 0, obs, LEFT, RIGHT), F(1, 2))
        self.assertEqual(forecast(never, 1, 0, obs, LEFT, None), F(11, 16))
        with self.assertRaises(ValueError):
            forecast(never, 1, 0, obs, LEFT, LEFT)

    def test_split(self):
        obs = {LEFT: (1, 1), RIGHT: (-1, 1)}
        for bit in (-1, 1):
            never = Policy(29, 3, 3, 4, 3)
            self.assertEqual(forecast(never, bit, 5, obs, RIGHT, None), F(1, 2))
            self.assertEqual(forecast(never, bit, 5, obs, LEFT, None), F(5, 6))

    def test_episode(self):
        for stage in (2, 3):
            m = Policy(5, 5, 11, 16, stage)
            for seed in range(20):
                self.assertEqual(play(m, seed), play(Policy.loads(m.dumps()), seed))
                self.assertEqual(sum(line.startswith("Buy ") for line in play(m, seed)), 2)
