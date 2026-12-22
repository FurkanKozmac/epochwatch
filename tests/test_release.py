"""Run groups and their colours, early stops, demo speed, version."""
import contextlib
import io
import re
import unittest

from . import helpers  # noqa: F401
from epochwatch import __version__, cli, config, demo
from epochwatch.state import Store
from epochwatch.sysinfo import History
from epochwatch.ui.panels import View, chart, epoch_table, events, run_list, summary
from epochwatch.ui.text import ANSI, FAMILIES, Theme, clock, nearest256

NAMES = ("small-s1", "wide-s1", "small-s2", "wide-s2")


def view(names=NAMES, color=True, cfg=None, stop=None):
    store = Store()
    for i, name in enumerate(names):
        store.apply(dict(event="run_start", run=name, time=100 * i, epochs=8))
        for epoch in range(1, 7):
            store.apply(dict(event="epoch", run=name, time=100 * i + epoch, epoch=epoch,
                             metrics={"val_loss": 2 - 0.1 * epoch - 0.01 * i}))
        store.apply(dict(event="run_end", run=name, time=100 * i + 9,
                         status="early_stop" if name == stop else "done", reason="patience"))
    return View(store, cfg or config.Config(), Theme(color, truecolor=True), History(), now=1000)


def code(v, name):
    return f"\033[{v.th.codes[v.colors()[name]]}m"


class Groups(unittest.TestCase):
    def test_seed_suffix(self):
        colors = view().colors()
        family = {n: c.split(".")[0] for n, c in colors.items()}
        self.assertEqual(family["small-s1"], family["small-s2"])
        self.assertEqual(family["wide-s1"], family["wide-s2"])
        self.assertNotEqual(family["small-s1"], family["wide-s1"])
        self.assertEqual(len(set(colors.values())), 4)

    def test_group_by(self):
        cfg = config.load(group_by=r"-(s\d+)$")
        self.assertEqual(cfg.group("small-s1"), cfg.group("wide-s1"))
        self.assertNotEqual(cfg.group("small-s1"), cfg.group("small-s2"))
        self.assertNotEqual(cfg.group("plain"), cfg.group("other"))
        self.assertEqual(config.load(group_by="^lr").group("lr-1"), config.load(group_by="^lr").group("lr-2"))
        with self.assertRaises(config.ConfigError):
            config.load(group_by="(")

    def test_shades_stay_apart_in_256_colours(self):
        shades = [nearest256(rgb) for family in FAMILIES for rgb in family]
        self.assertEqual(len(shades), len(set(shades)))

    def test_every_panel_uses_the_run_colour(self):
        v = view()
        listed = run_list(v, 100)
        legend = chart(v, 100, 16)[-1]
        for name in NAMES:
            self.assertIn(code(v, name) + "── " + name.split("-")[1], legend)
        for name, line in zip(NAMES, listed):
            self.assertIn(code(v, name) + name, line)
        for panel in (summary(v, 100), events(v, 100, 50)):
            for name in NAMES:
                self.assertIn(code(v, name) + name, "\n".join(panel))
        self.assertIn(f"\033[{v.th.codes['ACCENT']}m★", "\n".join(epoch_table(v, 100, 8)))

    def test_only_the_stars_are_accented_once_everything_is_over(self):
        v = view()
        accent = v.th.codes["ACCENT"]
        for panel in (run_list(v, 100), chart(v, 100, 16), summary(v, 100), events(v, 100, 20),
                      epoch_table(v, 100, 8)):
            rest = "\n".join(panel).replace(f"\033[{accent}m★\033[0m", "")
            self.assertNotIn(accent, rest)

    def test_plain_markers_of_groups_are_digits(self):
        self.assertIn("small  1 = s1 3 = s2   wide  2 = s1 4 = s2", chart(view(color=False), 100, 16)[-1])

    def test_legend_names_a_group_once(self):
        legend = ANSI.sub("", chart(view(), 100, 16)[-1])
        self.assertEqual(legend, "  small  ── s1 ── s2   wide  ── s1 ── s2")
        mixed = ANSI.sub("", chart(view(("base", "small-s1", "small-s2", "deep-s1")), 100, 16)[-1])
        self.assertEqual(mixed, "  ── base   small  ── s1 ── s2   ── deep-s1")

    def test_member_names(self):
        self.assertEqual(config.load().member("small-s1"), "s1")
        self.assertEqual(config.load(group_by=r"-(s\d+)$").member("small-s1"), "small")
        self.assertEqual(config.load(group_by="^lr").member("lr_3"), "3")


class EarlyStop(unittest.TestCase):
    def test_full_bar_and_note_under_the_run(self):
        v = view(stop="wide-s2", color=False)
        for width in (60, 81, 100):
            row = run_list(v, width)[3]
            self.assertNotIn("─", row, width)
            self.assertIn("━━━━", row)
        self.assertNotIn("early stop", run_list(v, 81)[3])
        self.assertTrue(run_list(v, 81)[3].endswith(clock(v.store.runs["wide-s2"].elapsed(v.now))))
        self.assertEqual(len(run_list(v, 81)), 5)
        self.assertEqual(run_list(v, 81)[4], "   ⎿  early stop · best 1.370 at ep 6")
        self.assertNotIn("•", "\n".join(chart(v, 100, 16)))
        self.assertIn("patience", "\n".join(events(v, 100, 20)))


class Flags(unittest.TestCase):
    def test_version(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli.main(["--version"])
        self.assertEqual(out.getvalue(), f"epochwatch {__version__}\n")

    def test_speed(self):
        for argv in (["--speed", "5"], ["--demo", "--speed", "0"], ["--demo", "--speed", "nan"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(argv)
        tick = cli.follow_demo(config.Config(), Theme(), speed=200)
        tick(0)
        view_, _ = tick(10)
        self.assertEqual(view_.now, demo.BASE + 2000)

    def test_demo_start(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["--demo-start", "5"])
        tick = cli.follow_demo(config.Config(), Theme(), speed=200, skip=920)
        view_, _ = tick(0)
        self.assertEqual(view_.now, demo.BASE + 920)
        runs = view_.store.runs
        self.assertEqual(runs["baseline"].status, "done")
        self.assertEqual(runs["augmented"].status, "running")


if __name__ == "__main__":
    unittest.main()
