import unittest

from . import helpers  # noqa: F401
from epochwatch.ui.braille import Canvas, line, scale
from epochwatch.ui.panels import axis_labels, fmt_delta


class Scaling(unittest.TestCase):
    def test_scale(self):
        self.assertEqual([scale(x, 1.0, 2.0, 8) for x in (1.0, 1.5, 2.0)], [0, 4, 7])
        self.assertEqual(scale(9, 0, 1, 8), 7)
        self.assertEqual(scale(-9, 0, 1, 8), 0)
        self.assertEqual(scale(5, 5, 5, 8), 3)  # flat: middle
        self.assertEqual(scale(5, 0, 10, 1), 0)

    def test_dots(self):
        canvas = Canvas(1, 1)
        for x, y in ((0, 0), (1, 3)):
            canvas.dot(x, y, "a")
        self.assertEqual(canvas.cells(), [[["⢁", "a"]]])
        full = Canvas(1, 1)
        for x in range(2):
            full.path([(x, 0), (x, 3)], "b")
        self.assertEqual(full.cells()[0][0][0], "⣿")

    def test_line_has_both_ends_and_no_gaps(self):
        points = list(line(0, 0, 7, 3))
        self.assertEqual((points[0], points[-1], len(points)), ((0, 0), (7, 3), 8))

    def test_the_run_drawn_last_owns_the_cell(self):
        canvas = Canvas(2, 1)
        canvas.path([(0, 0), (3, 0)], "a")
        canvas.path([(0, 1), (1, 1)], "b")
        self.assertEqual([c[1] for c in canvas.cells()[0]], ["b", "a"])

    def test_axis_labels_stay_distinct(self):
        self.assertEqual(axis_labels([1.6, 1.3, 1.0]), ["1.600", "1.300", "1.000"])
        labels = axis_labels([0.2901, 0.2897, 0.2893])
        self.assertEqual(len(set(labels)), 3, labels)

    def test_differences_follow_the_metric_precision(self):
        self.assertEqual(fmt_delta(0.00007, 0.986), "±0.000")
        self.assertEqual(fmt_delta(-0.0154, 0.986), "−0.015")
        self.assertEqual(fmt_delta(2.5, 812.0), "+2.5")


class Continuity(unittest.TestCase):
    def test_every_pixel_column_of_a_shallow_path_has_a_dot(self):
        canvas = Canvas(20, 3)
        canvas.path([(0, 2), (13, 2), (27, 5), (39, 5)], "r")
        for x in range(40):
            column, bits = x // 2, (0x47, 0xB8)[x % 2]  # the four dots of that half of a cell
            self.assertTrue(any(row[column] & bits for row in canvas.bits), x)
