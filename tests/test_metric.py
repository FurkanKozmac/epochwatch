import unittest

from . import helpers  # noqa: F401
from epochwatch import config
from epochwatch.state import Store


def store(mode, values, metric="val_loss"):
    s = Store(metric, mode)
    s.apply(dict(event="run_start", run="A", time=0, epochs=8))
    for i, value in enumerate(values, 1):
        s.apply(dict(event="epoch", run="A", time=60 * i, epoch=i, metrics={metric: value}))
    return s


class Direction(unittest.TestCase):
    def test_min_and_max(self):
        self.assertEqual(store("min", [3, 1, 2]).runs["A"].best, (1, 2))
        self.assertEqual(store("max", [1, 3, 2]).runs["A"].best, (3, 2))
        self.assertEqual(sum(k == "best" for _, _, k, _, _ in store("max", [1, 2, 3]).log), 2)

    def test_mode_is_guessed_from_the_name(self):
        for name in ("val_acc", "f1", "bleu", "reward"):
            self.assertEqual(config.load(metric=name).mode, "max", name)
        for name in ("val_loss", "cer", "perplexity"):
            self.assertEqual(config.load(metric=name).mode, "min", name)
        self.assertEqual(config.load(metric="val_acc", mode="min").mode, "min")

    def test_time_left_needs_planned_epochs(self):
        s = store("min", [3, 2])
        fraction, seconds = s.overall(120)
        self.assertAlmostEqual(fraction, 0.25)
        self.assertAlmostEqual(seconds, 6 * 60)
        s.apply(dict(event="run_start", run="B", time=130))  # no planned epochs
        self.assertEqual(s.overall(130), (None, None))
