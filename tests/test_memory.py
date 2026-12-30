import unittest
from fractions import Fraction as F
from itertools import product
from tempfile import TemporaryDirectory
from pathlib import Path

from beforequery.memory import advantage, bias, exhaustive
from beforequery.calibration import fit, Policy


class OneBitTests(unittest.TestCase):
    def test_threshold(self):
        self.assertGreater(advantage(27, 27)[3], 0)
        self.assertEqual(advantage(29, 29)[3], 0)
        self.assertEqual(advantage(29, 1)[3], F(1, 29))
        self.assertEqual(advantage(29, 3)[3], F(33, 32 * 29))
        self.assertEqual(advantage(29, 5)[3], F(535, 512 * 29))
        self.assertEqual(advantage(29, 0), (F(0),) * 4)

    def test_widths(self):
        for n in (5, 6, 13, 27, 29, 55, 101):
            widths = range(1, n + 1, 2)
            self.assertEqual(max(widths, key=lambda k: advantage(n, k)[3]), 5)
            self.assertEqual(max(widths, key=lambda k: advantage(n, k)[2]), widths[-1])

    def test_all_maps(self):
        for n in range(1, 5):
            results = exhaustive(n)
            self.assertEqual(results[0], (0, 2 ** (2**n - 1)))
            for j in (1, 2, 3):
                self.assertEqual(results[j][0], max(advantage(n, k)[j] for k in range(1, n+1, 2)))
            if n % 2:
                self.assertEqual(results[2][1], 2 ** (n - 1))

    def test_one_bit_in_use(self):
        m = Policy(4, 3, 3, 4, 3)
        words = list(product((1, -1), repeat=4))
        for i in range(4):
            hits = sum(m.plan(m.write(w), i)[0] == w[i] for w in words)
            self.assertEqual(2 * F(hits, len(words)) - 1, bias(3) if i < 3 else 0)
        self.assertEqual(m.plan(-1, 2), (-1, True))
        self.assertEqual(m.plan(-1, 3), (1, False))

    def test_reloading_and_cost_identity(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "reader.json"
            for j in (2, 3):
                for seed in range(10):
                    model = fit(29, 32, seed, j)
                    path.write_text(model.dumps(), encoding="utf-8")
                    loaded = Policy.loads(path.read_text(encoding="utf-8"))
                    self.assertEqual(model, loaded)
                    for flip in (False, True):
                        self.assertEqual(sum(loaded.audit(flip)), advantage(29, loaded.width)[j])
                    self.assertLess(loaded.audit(True)[0], loaded.audit()[0])

    def test_bad_inputs(self):
        for thunk in (lambda: bias(2), lambda: advantage(5, 7), lambda: exhaustive(5),
                      lambda: fit(0, 3, 2, 3), lambda: Policy(1, 1, 7, 4, 3)):
            with self.assertRaises(ValueError):
                thunk()
