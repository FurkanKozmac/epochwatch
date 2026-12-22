import json
import os
import tempfile
import unittest
from unittest import mock

from . import helpers  # noqa: F401
from epochwatch import Logger, config
from epochwatch.events import Tail, parse_line
from epochwatch.state import Store


def line(**fields):
    return json.dumps(fields)


class Parsing(unittest.TestCase):
    def test_accepts_events_and_rejects_the_rest(self):
        self.assertEqual(parse_line(line(event="epoch", run="A", time=1, epoch=1))["epoch"], 1)
        self.assertIsNotNone(parse_line(line(event="note", time=1, text="hi")))
        for bad in ("", "not json", "[1]", line(event="other", run="A", time=1),
                    line(event="epoch", time=1), line(event="epoch", run="A"),
                    line(event="epoch", run="A", time="now"), line(event="epoch", run="A", time=1e40)):
            self.assertIsNone(parse_line(bad), bad)

    def test_tail_waits_for_whole_lines_and_notices_truncation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "e.jsonl")
            tail = Tail(path)
            self.assertEqual(tail.read(), ([], False))  # no file yet
            text = line(event="note", time=1, text="çok") + "\n"
            data = text.encode()
            with open(path, "wb") as f:
                f.write(data[:7])
            self.assertEqual(tail.read()[0], [])
            with open(path, "ab") as f:
                f.write(data[7:])
            self.assertEqual([e["text"] for e in tail.read()[0]], ["çok"])
            with open(path, "w") as f:
                f.write(line(event="note", time=2, text="x") + "\n")
            events, restarted = tail.read()
            self.assertTrue(restarted)
            self.assertEqual(len(events), 1)

    def test_broken_field_types_do_not_raise(self):
        store = Store()
        store.apply(dict(event="run_start", run="A", time=1, epochs="many", steps_per_epoch=-1))
        store.apply(dict(event="epoch", run="A", time=2, epoch="one", metrics=[1]))
        store.apply(dict(event="epoch", run="A", time=3, epoch=1, metrics={"val_loss": float("nan")}))
        self.assertIsNone(store.runs["A"].best)


class Logging(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "sub", "runs.jsonl")

    def read(self):
        with open(self.path, encoding="utf-8") as f:
            return [parse_line(x) for x in f]

    def test_lines_are_visible_at_once_and_metrics_are_grouped(self):
        log = Logger(self.path)
        self.addCleanup(log.close)
        log.epoch(run="B", epoch=3, val_loss=0.97, lr=1e-4, tokens=10)
        event, = self.read()  # read before close
        self.assertEqual(event["metrics"], {"val_loss": 0.97, "lr": 1e-4})
        self.assertEqual(event["tokens"], 10)

    def test_step_every(self):
        with Logger(self.path) as log:
            for i in range(1, 26):
                log.step("A", i)
        self.assertEqual([e["step"] for e in self.read()], [1, 11, 21])

    def test_context_manager(self):
        with Logger(self.path) as log:
            with log.run("A", epochs=2) as run:
                run.epoch(1, val_loss=1.0)
            with log.run("B") as run:
                run.early_stop("plateau")
            with self.assertRaises(ZeroDivisionError):
                with log.run("C"):
                    1 / 0
        ends = [(e["run"], e["status"], e.get("reason")) for e in self.read() if e["event"] == "run_end"]
        self.assertEqual(ends, [("A", "done", None), ("B", "early_stop", "plateau"),
                                ("C", "failed", "ZeroDivisionError")])

    def test_dead_process_without_run_end(self):
        with Logger(self.path) as log:
            log.run_start("A", epochs=2)
        event = self.read()[0]
        store = Store()
        store.apply(event)
        store.check_processes()
        self.assertEqual(store.runs["A"].status, "running")
        with mock.patch("epochwatch.state.pid_alive", return_value=False):
            store.check_processes()
        self.assertEqual(store.runs["A"].status, "interrupted")


class Settings(unittest.TestCase):
    def test_toml_without_a_parser_explains_what_to_do(self):
        with mock.patch("epochwatch.config._toml_module", return_value=None):
            with self.assertRaisesRegex(config.ConfigError, "3.11.*tomli.*flags"):
                config.load("x.toml")
            self.assertEqual(config.load(metric="acc").mode, "max")  # flags need no parser

    @unittest.skipIf(config._toml_module() is None, "no TOML parser on this Python")
    def test_example_file_and_precedence(self):
        path = os.path.join(helpers.ROOT, "examples", "epochwatch.toml")
        cfg = config.load(path, env={"EPOCHWATCH_ACCENT": "#112233"})
        self.assertEqual((cfg.ref, cfg.labels["run2"], cfg.accent), ("run1", "augmented", "#112233"))
        self.assertEqual(config.load(path, accent="#445566", ref="run2").accent, "#445566")
