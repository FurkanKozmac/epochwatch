"""Writes one JSON event per line. Standard library only; torch is used only if already imported."""
import json
import os
import socket
import sys
import time

DEFAULT_PATH = "runs.jsonl"


def _plain(value):
    """numpy / torch scalars to plain Python numbers, anything else unknown to str."""
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (ValueError, RuntimeError, TypeError):
            pass
    return str(value)


def _mps_memory():
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if not torch.backends.mps.is_available():
            return None
        used = int(torch.mps.driver_allocated_memory())
        return {"mps": used} if used else None  # zero: training is not on the GPU
    except Exception:  # never let monitoring break a training run
        return None


class Logger:
    """Appends events to `path` (default: $EPOCHWATCH_FILE, else runs.jsonl).

    step_every: only every Nth call to step() per run is written (the first one always is).
    Every written line is flushed at once, so a viewer sees it immediately.
    """

    def __init__(self, path=None, step_every=10):
        if step_every < 1:
            raise ValueError("step_every must be at least 1")
        self.path = os.fspath(path or os.environ.get("EPOCHWATCH_FILE") or DEFAULT_PATH)
        self.step_every = step_every
        self._steps = {}
        folder = os.path.dirname(self.path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        self._file = open(self.path, "a", encoding="utf-8")

    def _write(self, event, run=None, **fields):
        record = {"event": event, "time": round(time.time(), 3)}
        if run is not None:
            record["run"] = str(run)
        record.update((k, v) for k, v in fields.items() if v is not None)
        self._file.write(json.dumps(record, default=_plain, ensure_ascii=False) + "\n")
        self._file.flush()

    def session(self, *, model=None, params=None, trainable_params=None, adapter=None, device=None,
                dtype=None, batch=None, lr=None, dataset=None, notes=None):
        """What is being trained, shown in the viewer's header. Write it once per file.
        Everything is optional; `dataset` is the number of examples (or a short text)."""
        self._write("session", model=model, params=params, trainable_params=trainable_params,
                    adapter=adapter, device=device, dtype=dtype, batch=batch, lr=lr,
                    dataset=dataset, notes=notes)

    def session_from_model(self, model, /, **fields):
        """session() with params and trainable_params counted from a torch module.
        Fields you pass win over the counted ones."""
        try:
            total = trainable = 0
            for p in model.parameters():
                size = p.numel()
                total += size
                trainable += size if p.requires_grad else 0
            fields = {"params": total, "trainable_params": trainable, **fields}
        except Exception:  # never let monitoring break a training run
            pass
        fields.setdefault("model", type(model).__name__)
        self.session(**fields)

    def run_start(self, run, epochs=None, steps_per_epoch=None, desc=None, resume=False):
        self._steps.pop(str(run), None)
        self._write("run_start", run, epochs=epochs, steps_per_epoch=steps_per_epoch, desc=desc,
                    resume=resume or None, pid=os.getpid(), host=socket.gethostname())

    def plan(self, run, epochs=None, desc=None):
        """Announce a run that has not started yet."""
        self._write("run_start", run, planned=True, epochs=epochs, desc=desc)

    def epoch(self, run, epoch, *, step=None, duration=None, tokens=None, samples=None, mem=None,
              **metrics):
        """One finished epoch. Every other keyword argument is a metric. tokens and samples
        are running totals."""
        self._write("epoch", run, epoch=epoch, metrics=metrics, step=step, duration=duration,
                    tokens=tokens, samples=samples, mem=mem or _mps_memory())

    def step(self, run, step, *, epoch=None, tokens=None, samples=None, mem=None, **metrics):
        """`step` counts optimizer steps from the start of the run."""
        calls = self._steps.get(str(run), 0)
        self._steps[str(run)] = calls + 1
        if calls % self.step_every:
            return
        self._write("step", run, step=step, epoch=epoch, metrics=metrics or None, tokens=tokens,
                    samples=samples, mem=mem or _mps_memory())

    def eval(self, run, *, step=None, epoch=None, **metrics):
        """A validation between two epochs."""
        self._write("eval", run, step=step, epoch=epoch, metrics=metrics)

    def run_end(self, run, status="done", reason=None):
        """status: done, early_stop or failed."""
        self._write("run_end", run, status=status, reason=reason)

    def note(self, text, run=None):
        self._write("note", run, text=str(text))

    def run(self, run, epochs=None, steps_per_epoch=None, desc=None, resume=False):
        """with log.run("augmented", epochs=8) as r: ... writes run_start and run_end, also on errors."""
        return _Run(self, run, dict(epochs=epochs, steps_per_epoch=steps_per_epoch, desc=desc,
                                    resume=resume))

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _Run:
    """A Logger bound to one run name."""

    def __init__(self, log, name, start):
        self._log, self.name, self._start = log, name, start
        self._status, self._reason = "done", None

    def __enter__(self):
        self._log.run_start(self.name, **self._start)
        return self

    def __exit__(self, kind, error, trace):
        if kind is not None:
            self._log.run_end(self.name, status="failed", reason=kind.__name__)
        else:
            self._log.run_end(self.name, status=self._status, reason=self._reason)
        return False  # the exception keeps propagating

    def epoch(self, epoch, **fields):
        self._log.epoch(self.name, epoch, **fields)

    def step(self, step, **fields):
        self._log.step(self.name, step, **fields)

    def eval(self, **fields):
        self._log.eval(self.name, **fields)

    def note(self, text):
        self._log.note(text, run=self.name)

    def early_stop(self, reason=None):
        """Mark the run as stopped early; run_end is written when the with block ends."""
        self._status, self._reason = "early_stop", reason
