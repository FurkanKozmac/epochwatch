"""Turns events into the state of each run. No I/O apart from the optional pid check."""
import math
import os
import socket
import statistics
from collections import deque

ENDED = ("done", "early_stop", "failed")


def number(x):
    """x as a float if it is a finite number, else None."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    try:
        return float(x) if math.isfinite(x) else None
    except OverflowError:
        return None


def positive(x):
    x = number(x)
    return x if x is not None and x > 0 else None


def better(a, b, mode):
    """True if metric value a beats b."""
    return a < b if mode == "min" else a > b


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (OSError, OverflowError):
        pass  # exists but not ours, or not checkable
    return True


def fmt_metric(x):
    if x is None:
        return "—"
    if x != 0 and (abs(x) >= 10000 or abs(x) < 0.001):
        return f"{x:.2e}"
    return f"{x:.3f}" if abs(x) < 100 else f"{x:.1f}"


def fmt_epoch(x):
    return str(int(x)) if x == int(x) else f"{x:.1f}"


class Run:
    def __init__(self, name):
        self.name = name
        self.desc = ""
        self.planned_epochs = None
        self.spe = None  # steps per epoch
        self.clear()

    def clear(self):
        self.status = "planned"
        self.start = self.end = self.reason = self.pid = self.host = self.last_time = None
        self.records = {}  # epoch -> dict
        self.evals = []    # (x, value)
        self.last_step = None  # (step, time)
        self.counters = deque(maxlen=2)  # (time, tokens, samples)
        self.mem = {}
        self.best = None  # (value, x)

    @property
    def epochs_done(self):
        return max(self.records, default=0)

    def epoch_records(self):
        return [self.records[k] for k in sorted(self.records)]

    def series(self, metric):
        """(epoch position, value) of every validation, in epoch order."""
        points = [(r["epoch"], number(r["metrics"].get(metric))) for r in self.records.values()]
        return sorted(p for p in points + self.evals if p[1] is not None)

    def durations(self):
        return [r["duration"] for r in self.epoch_records() if r["duration"]]

    def elapsed(self, now):
        if self.start is None:
            return None
        end = self.end if self.end is not None else now if self.status == "running" else self.last_time
        return max(0.0, end - self.start)

    def last_known_step(self):
        steps = [r["step"] for r in self.records.values() if r["step"] is not None]
        if self.last_step:
            steps.append(self.last_step[0])
        if steps:
            return int(max(steps))
        return int(self.epochs_done * self.spe) if self.spe and self.epochs_done else None

    def tokens(self):
        return next((c[1] for c in reversed(self.counters) if c[1] is not None), None)

    def throughput(self):
        """(rate, unit) from the last two counter updates."""
        if len(self.counters) < 2:
            return None
        (t0, tok0, smp0), (t1, tok1, smp1) = self.counters
        for a, b, unit in ((tok0, tok1, "tok/s"), (smp0, smp1, "samples/s")):
            if a is not None and b is not None and b > a and t1 > t0:
                return (b - a) / (t1 - t0), unit
        return None


class Store:
    def __init__(self, metric="val_loss", mode="min"):
        self.metric, self.mode = metric, mode
        self.reset()

    def reset(self):
        self.runs = {}  # in order of first appearance
        self.session = None  # fields of the latest session event
        self.log = deque(maxlen=200)  # (time, run, kind, text, seen)

    def _say(self, when, run, kind, text, seen):
        self.log.append((when, run, kind, text, seen))

    def apply(self, event, seen=None):
        """Add one event. `seen` is when the viewer received it (for the highlight).
        A malformed event is ignored rather than allowed to stop the viewer."""
        try:
            self._apply(event, seen)
        except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
            pass

    def _apply(self, e, seen):
        kind, when = e["event"], float(e["time"])
        name = str(e["run"]) if e.get("run") is not None else None
        if kind == "session":
            self.session = {k: v for k, v in e.items() if k not in ("event", "time", "run")}
            return
        if kind == "note":
            self._say(when, name, "note", str(e.get("text", "")), seen)
            return
        run = self.runs.get(name)
        if run is None:
            run = self.runs[name] = Run(name)
        if kind == "run_start":
            self._start(run, e, when, seen)
            return
        if run.status == "planned":  # data without a run_start: it is running
            run.status, run.start = "running", when
        run.last_time = when
        if kind == "run_end":
            status = e.get("status") if e.get("status") in ENDED else "done"
            run.status, run.end = status, when
            run.reason = str(e["reason"]) if e.get("reason") else None
            self._say(when, name, status, self._end_text(run), seen)
            return
        metrics = e.get("metrics") if isinstance(e.get("metrics"), dict) else {}
        step = number(e.get("step"))
        if isinstance(e.get("mem"), dict):
            run.mem = {k: v for k, v in e["mem"].items() if number(v) is not None}
        if number(e.get("tokens")) is not None or number(e.get("samples")) is not None:
            run.counters.append((when, number(e.get("tokens")), number(e.get("samples"))))
        if kind == "step":
            if step is not None:
                run.last_step = (step, when)
            return
        x = number(e.get("epoch"))
        if x is None:
            if kind == "epoch":
                return
            x = step / run.spe if step is not None and run.spe else float(run.epochs_done)
        if kind == "epoch":
            duration = positive(e.get("duration"))
            if duration is None:
                before = [r["time"] for k, r in run.records.items() if k < x]
                since = max(before) if before else run.start
                duration = positive(when - since) if since is not None else None
            run.records[x] = dict(epoch=x, time=when, duration=duration, step=step, metrics=metrics)
        else:
            value = number(metrics.get(self.metric))
            if value is not None:
                run.evals.append((x, value))
        value = number(metrics.get(self.metric))
        if value is None:
            return
        if run.best is None:
            run.best = (value, x)
        elif better(value, run.best[0], self.mode):
            run.best = (value, x)
            self._say(when, name, "best",
                      f"new best {self.metric} {fmt_metric(value)} (epoch {fmt_epoch(x)})", seen)

    def _start(self, run, e, when, seen):
        planned = bool(e.get("planned"))
        if not (e.get("resume") or planned):
            run.clear()
        if positive(e.get("epochs")):
            run.planned_epochs = positive(e["epochs"])
        if positive(e.get("steps_per_epoch")):
            run.spe = positive(e["steps_per_epoch"])
        if e.get("desc"):
            run.desc = str(e["desc"])
        if planned:
            return
        run.status, run.end, run.reason = "running", None, None
        run.start = run.start if e.get("resume") and run.start is not None else when
        run.last_time = when
        run.pid = e.get("pid") if isinstance(e.get("pid"), int) and e["pid"] > 0 else None
        run.host = e.get("host")
        self._say(when, run.name, "start", "run resumed" if e.get("resume") else "run started", seen)

    def _end_text(self, run):
        if run.status == "failed":
            return "run failed" + (f" · {run.reason}" if run.reason else "")
        head = "early stop" if run.status == "early_stop" else "run finished"
        if run.best:
            head += f" · best {fmt_metric(run.best[0])} at epoch {fmt_epoch(run.best[1])}"
        if run.status == "early_stop" and run.reason:
            head += f" · {run.reason}"
        return head

    def check_processes(self):
        """A run with no run_end whose process on this machine is gone was interrupted."""
        if os.name != "posix":
            return
        host = socket.gethostname()
        for run in self.runs.values():
            if run.pid and run.host == host and run.status in ("running", "interrupted"):
                run.status = "running" if pid_alive(run.pid) else "interrupted"

    # ---- derived numbers ------------------------------------------------------
    def active(self):
        """The running run updated last, else the run updated last."""
        seen = [r for r in self.runs.values() if r.last_time is not None]
        running = [r for r in seen if r.status == "running"]
        return max(running or seen, key=lambda r: r.last_time, default=None)

    def reference(self, name=None):
        if name in self.runs:
            return self.runs[name]
        return next(iter(self.runs.values()), None)

    def epoch_seconds(self, run=None):
        """Median epoch duration of `run`, else of the latest epochs of any run."""
        if run and run.durations():
            return statistics.median(run.durations()[-5:])
        every = sorted((r["time"], r["duration"]) for x in self.runs.values()
                       for r in x.records.values() if r["duration"])
        return statistics.median(d for _, d in every[-5:]) if every else None

    def epoch_fraction(self, run, now):
        """(fraction of the current epoch, step inside it or None if estimated from time)."""
        if run.status != "running":
            return 0.0, None
        last = run.records.get(run.epochs_done)
        if run.last_step and run.spe and (not last or run.last_step[1] >= last["time"]):
            base = last["step"] if last and last["step"] is not None else run.epochs_done * run.spe
            into = max(0.0, run.last_step[0] - base)
            return min(0.99, into / run.spe), int(min(into, run.spe))
        seconds = self.epoch_seconds(run)
        since = last["time"] if last else run.start
        if not seconds or since is None:
            return 0.0, None
        return max(0.0, min(0.99, (now - since) / seconds)), None

    def overall(self, now):
        """(fraction done, seconds left); each None when the event file does not tell enough."""
        done = total = left = 0.0
        known_total = known_left = True
        for run in self.runs.values():
            ran = run.epochs_done
            if run.status in ENDED or run.status == "interrupted":
                done += ran
                total += ran
                continue
            if not run.planned_epochs:
                known_total = False
                continue
            part = self.epoch_fraction(run, now)[0]
            have = min(run.planned_epochs, ran + part)
            done += have
            total += run.planned_epochs
            rate = self.epoch_seconds(run)
            if rate is None:
                known_left = False
            else:
                left += (run.planned_epochs - have) * rate
        busy = any(r.status in ("running", "planned") for r in self.runs.values())
        fraction = done / total if known_total and total else None
        return fraction, left if busy and known_total and known_left else None
