"""The session event and the header block."""
import os
import tempfile
import unittest

from . import helpers  # noqa: F401
from epochwatch import Logger, __version__, config
from epochwatch.events import parse_line
from epochwatch.state import Store
from epochwatch.sysinfo import History
from epochwatch.ui.layout import frame
from epochwatch.ui.panels import View, _count, header
from epochwatch.ui.text import Theme


class Param:
    def __init__(self, size, grad):
        self.size, self.requires_grad = size, grad

    def numel(self):
        return self.size


class Model:
    def parameters(self):
        return [Param(900, False), Param(100, True)]


def logged(write):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "r.jsonl")
        with Logger(path) as log:
            write(log)
        with open(path, encoding="utf-8") as f:
            return [parse_line(x) for x in f]


def view(**session):
    store = Store()
    if session:
        store.apply(dict(event="session", time=1, **session))
    return View(store, config.Config(), Theme(), History(), now=2, title="r.jsonl", file="r.jsonl")


class Session(unittest.TestCase):
    def test_logger_counts_parameters_and_leaves_out_missing_fields(self):
        event, = logged(lambda log: log.session_from_model(Model(), batch=8))
        self.assertEqual((event["model"], event["params"], event["trainable_params"], event["batch"]),
                         ("Model", 1000, 100, 8))
        self.assertNotIn("adapter", event)
        event, = logged(lambda log: log.session_from_model(object(), model="x"))
        self.assertEqual(event["model"], "x")
        self.assertNotIn("params", event)

    def test_block_shows_what_is_there(self):
        v = view(model="m", params=124_000_000, trainable_params=1_900_000, adapter="LoRA r8",
                 dtype="torch.float16", lr=3e-4)
        lines = header(v, 100, block=True)
        self.assertEqual(len(lines), 3)
        self.assertIn(f"epochwatch v{__version__}", lines[0])
        self.assertNotIn("r.jsonl", lines[0])
        self.assertIn("m · 124M params · LoRA r8 · 1.9M trainable (1.5%)", lines[1])
        self.assertTrue(lines[2].endswith("float16 · lr 3e-4 · r.jsonl"), lines[2])
        self.assertNotIn("batch", lines[2])

    def test_one_line_without_a_session_or_room(self):
        self.assertEqual(len(header(view(), 100, block=True)), 1)
        v = view(model="m")
        for width, height in ((60, None), (100, 12)):
            self.assertNotIn(f"v{__version__}", "\n".join(frame(v, width, height)))
        self.assertIn(f"v{__version__}", frame(v, 100)[0])

    def test_broken_values_are_harmless(self):
        v = view(model=["x"], params="many", trainable_params=-1, batch=None, lr="fast",
                 notes="a\x1b[2J")
        self.assertNotIn("\x1b", "\n".join(header(v, 100, block=True)))

    def test_counts(self):
        self.assertEqual([_count(n) for n in (240e6, 2.9e6, 850_000, 999_999_999, 12)],
                         ["240M", "2.9M", "850k", "1B", "12"])
