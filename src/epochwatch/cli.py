"""Command line: live view, --snapshot, --demo."""
import argparse
import os
import shutil
import sys
import threading
import time

from . import __version__, config, demo, sysinfo
from .events import Tail
from .logger import DEFAULT_PATH
from .state import Store
from .ui.layout import frame
from .ui.panels import View
from .ui.term import live
from .ui.text import Theme


class Files:
    """Follows the event files and keeps the store up to date."""

    def __init__(self, paths, store):
        self.tails = [Tail(p) for p in paths]
        self.store = store
        self.loaded = False

    def poll(self, mono=None):
        batches = [t.read() for t in self.tails]
        if any(restarted for _, restarted in batches):  # a file was rewritten: start over
            self.store.reset()
            self.tails = [Tail(t.path) for t in self.tails]
            self.loaded = False
            batches = [t.read() for t in self.tails]
        new = [e for events, _ in batches for e in events]
        if len(self.tails) > 1:
            new.sort(key=lambda e: e["time"])
        for event in new:
            self.store.apply(event, mono if self.loaded else None)  # history is not highlighted
        self.loaded = True
        self.store.check_processes()

    def missing(self):
        absent = [t.path for t in self.tails if not os.path.exists(t.path)]
        return f"waiting for {', '.join(absent)}" if absent else "waiting for events"


def file_label(paths):
    more = f" +{len(paths) - 1}" if len(paths) > 1 else ""
    return os.path.basename(paths[0]) + more


def follow_files(paths, cfg, theme):
    store = Store(cfg.metric, cfg.mode)
    files = Files(paths, store)
    history = sysinfo.History()
    samples = []
    title = cfg.title or os.path.basename(paths[0])
    last = {"files": 0.0, "system": 0.0}
    sampler = [None]

    def tick(mono):
        if not files.loaded or mono - last["files"] >= 0.5:
            files.poll(mono)
            last["files"] = mono
        # system tools can be slow, so they run beside the animation
        if mono - last["system"] >= 10 and not (sampler[0] and sampler[0].is_alive()):
            sampler[0] = threading.Thread(target=lambda: samples.append(sysinfo.sample()), daemon=True)
            sampler[0].start()
            last["system"] = mono
        if samples:
            history.add(samples.pop())
        view = View(store, cfg, theme, history, now=time.time(), mono=mono, title=title,
                    missing=files.missing(), file=file_label(paths))
        return view, any(r.status == "running" for r in store.runs.values())

    return tick


def follow_demo(cfg, theme, speed=demo.SPEED, skip=0.0):
    events, starts = demo.timeline()
    store = Store(cfg.metric, cfg.mode)
    state = {"start": None, "next": 0}
    end = events[-1][0]
    first = min(demo.BASE + skip, end)  # --demo-start: the session opens part way through

    def tick(mono):
        if state["start"] is None:
            state["start"] = mono
        now = first + (mono - state["start"]) * speed
        if now > end + 6 * speed:  # hold the final screen, then begin again
            store.reset()
            state.update(start=mono, next=0)
            now = first
        while state["next"] < len(events) and events[state["next"]][0] <= now:
            when, event = events[state["next"]]
            store.apply(event, None if skip and when <= first else mono)  # skipped part is history
            state["next"] += 1
        return View(store, cfg, theme, demo.system(now), now=now, mono=mono, title=cfg.title,
                    file=demo.FILE), True

    return tick


def snapshot(a, cfg, paths):
    """One plain-text frame."""
    theme = Theme(False, accent=cfg.accent)
    store = Store(cfg.metric, cfg.mode)
    if a.demo:
        events, starts = demo.timeline()
        now = demo.moment(starts)
        for when, event in events:
            if when <= now:
                store.apply(event)
        view = View(store, cfg, theme, demo.system(now), now=now, title=cfg.title, file=demo.FILE)
    else:
        files = Files(paths, store)
        files.poll()
        history = sysinfo.History()
        history.add(sysinfo.sample())
        view = View(store, cfg, theme, history, now=time.time(),
                    title=cfg.title or os.path.basename(paths[0]), missing=files.missing(),
                    file=file_label(paths))
    width = max(30, a.width or shutil.get_terminal_size((100, 30)).columns)
    return "\n".join(frame(view, width, a.height))


def positive_float(text):
    value = float(text)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError("must be a positive number")
    return value


def seconds(text):
    value = float(text)
    if not 0 <= value < float("inf"):
        raise argparse.ArgumentTypeError("must be zero or more seconds")
    return value


def parser():
    ap = argparse.ArgumentParser(prog="epochwatch", description="Watch training runs from a JSON Lines event file.")
    ap.add_argument("files", nargs="*", help=f"event files (default: $EPOCHWATCH_FILE or {DEFAULT_PATH})")
    ap.add_argument("--config", metavar="TOML", help="settings file (Python 3.11+ or tomli)")
    ap.add_argument("--metric", help="metric to rank runs by (default: val_loss)")
    ap.add_argument("--mode", choices=("min", "max"), help="whether lower or higher is better")
    ap.add_argument("--ref", metavar="RUN", help="reference run for differences (default: the first)")
    ap.add_argument("--group-by", metavar="REGEX",
                    help="runs with the same first capture share a colour (default: <group>-s<seed>)")
    ap.add_argument("--accent", metavar="HEX", help="accent colour, else $EPOCHWATCH_ACCENT")
    ap.add_argument("--snapshot", "--once", action="store_true", help="print one plain-text frame and exit")
    ap.add_argument("--width", type=int, help="snapshot width")
    ap.add_argument("--height", type=int, help="snapshot height (default: everything)")
    ap.add_argument("--demo", action="store_true", help="show a simulated training session")
    ap.add_argument("--speed", type=positive_float, metavar="N",
                    help=f"demo only: simulated seconds per second (default: {demo.SPEED})")
    ap.add_argument("--demo-start", type=seconds, metavar="SECONDS",
                    help="demo only: open this many simulated seconds into the session")
    ap.add_argument("--version", action="version", version=f"epochwatch {__version__}")
    return ap


def main(argv=None):
    ap = parser()
    a = ap.parse_args(argv)
    if a.demo and a.files:
        ap.error("--demo does not take event files")
    if a.speed and not a.demo:
        ap.error("--speed needs --demo")
    if a.demo_start is not None and not a.demo:
        ap.error("--demo-start needs --demo")
    try:
        cfg = config.load(a.config, a.metric, a.mode, a.ref, a.accent, os.environ, a.group_by)
    except config.ConfigError as error:
        ap.error(str(error))
    if a.demo:
        cfg.title = cfg.title or "demo"
    paths = a.files or [os.environ.get("EPOCHWATCH_FILE") or DEFAULT_PATH]
    ansi_ok = sys.stdout.isatty() and os.environ.get("TERM", "") not in ("", "dumb")
    if a.snapshot or not ansi_ok:
        try:
            print(snapshot(a, cfg, paths))
        except UnicodeEncodeError:
            ap.error("the terminal encoding cannot print these characters; set PYTHONIOENCODING=utf-8")
        return
    theme = Theme("NO_COLOR" not in os.environ,
                  os.environ.get("COLORTERM", "").lower() in ("truecolor", "24bit"), cfg.accent)
    live(follow_demo(cfg, theme, a.speed or demo.SPEED, a.demo_start or 0.0) if a.demo else follow_files(paths, cfg, theme))
