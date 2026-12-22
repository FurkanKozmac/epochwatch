"""Golden frames of the demo. After a deliberate change: UPDATE_SNAPSHOTS=1 python -m unittest"""
import os
import unittest

from . import helpers
from epochwatch import cli, config
from epochwatch.state import Store
from epochwatch.sysinfo import History, parse_meminfo, parse_nvidia, parse_swapusage, parse_vm_stat
from epochwatch.ui.layout import frame
from epochwatch.ui.panels import View
from epochwatch.ui.text import Theme, vlen

FIXTURES = os.path.join(helpers.ROOT, "tests", "fixtures")


def demo_frame(width, height=None):
    args = ["--demo", "--snapshot", "--width", str(width)] + (["--height", str(height)] if height else [])
    return cli.snapshot(cli.parser().parse_args(args), config.Config(title="demo"), [])


class Snapshots(unittest.TestCase):
    def test_golden_frames(self):
        for width in (60, 90, 140, 188):
            with self.subTest(width=width):
                path = os.path.join(FIXTURES, f"demo_{width}.txt")
                got = demo_frame(width) + "\n"
                if os.environ.get("UPDATE_SNAPSHOTS"):
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(got)
                with open(path, encoding="utf-8") as f:
                    self.assertEqual(got, f.read())
                self.assertLessEqual(max(map(vlen, got.splitlines())), min(width, 160))
                self.assertNotIn("\033", got)

    def test_panels_per_width(self):
        narrow, medium, wide = demo_frame(60), demo_frame(90), demo_frame(140)
        for word in ("val_loss by epoch", "summary", "events"):
            self.assertNotIn(word, narrow)
            self.assertIn(word, medium)
        self.assertIn("ram ", narrow)
        side_by_side = lambda text: any("baseline" in x and "val_loss by epoch" in x for x in text.splitlines())
        self.assertTrue(side_by_side(wide))
        self.assertFalse(side_by_side(medium))

    def test_any_size_fits(self):
        for width in (30, 60, 74, 75, 109, 110, 139, 140, 200):
            for height in (6, 12, 24, 40, 80):
                lines = demo_frame(width, height).split("\n")
                self.assertEqual(len(lines), height, (width, height))
                self.assertLessEqual(max(map(vlen, lines)), min(width, 160), (width, height))

    def test_only_runs_in_the_file_and_hostile_text(self):
        store = Store()
        view = View(store, config.Config(), Theme(), History(), now=10, missing="waiting for x.jsonl")
        self.assertIn("waiting for x.jsonl", "\n".join(frame(view, 140)))
        store.apply(dict(event="run_start", run="only\033[2J", time=1, planned=True))
        store.apply(dict(event="note", time=2, text="a\nb\033]0;x\a 漢字" * 20))
        for width in (60, 140):
            text = "\n".join(frame(view, width))
            self.assertNotIn("\033", text)
            self.assertLessEqual(max(map(vlen, text.split("\n"))), width)

    def test_many_runs_in_a_short_window(self):
        store = Store()
        for i in range(40):
            store.apply(dict(event="run_start", run=f"r{i}", time=i, planned=True))
        lines = frame(View(store, config.Config(), Theme(), History(), now=50), 140, 24)
        self.assertEqual(len(lines), 24)
        self.assertIn("more runs", "\n".join(lines))


class SystemInfo(unittest.TestCase):
    def test_parsers(self):
        vm = "(page size of 16384 bytes)\nPages active: 65536.\nPages wired down: 65536.\n" \
             "Pages occupied by compressor: 0.\n"
        self.assertEqual(parse_vm_stat(vm, 32 * 2**30), (2.0, 32.0))
        self.assertEqual(parse_swapusage("total = 2048,00M  used = 1024,00M  free = 1M"), (1.0, 2.0))
        info = parse_meminfo("MemTotal: 2097152 kB\nMemAvailable: 1048576 kB\nSwapTotal: 0 kB\n")
        self.assertEqual(info, {"ram": (1.0, 2.0)})
        self.assertEqual(parse_nvidia("1024, 2048\n1024, 2048\n"), (2.0, 4.0))
        self.assertIsNone(parse_nvidia("NVIDIA-SMI has failed"))
