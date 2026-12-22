"""A made-up training session on a simulated clock. Deterministic."""
import random
import time

from .sysinfo import History

BASE = time.mktime((2026, 1, 15, 22, 0, 0, 0, 0, -1))  # local, so clock times look the same anywhere
SPE, BATCH_TOKENS, EPOCH_SECONDS = 500, 512, 92
FILE = "runs.jsonl"  # the header names a file, as a real session would
SESSION = dict(model="tiny-transformer", params=124_000_000, trainable_params=1_900_000,
               adapter="LoRA r8", device="mps", dtype="float16", batch=16, lr=3e-4, dataset=8000)
SPEED = 36  # simulated seconds per real second: one tour takes about 100 s

# run, description, val_loss per epoch, planned epochs, lr
RUNS = (
    ("baseline", "default settings",
     (1.602, 1.371, 1.248, 1.162, 1.109, 1.066, 1.041, 1.052), 8, 3e-4),
    ("augmented", "with augmentation", (1.415, 1.180, 1.036, 0.970, 0.991, 1.018), 8, 3e-4),
    ("wider-s1", "twice the hidden size", (1.322, 1.097, 0.981, 0.932, 0.898, 0.884, 0.879, 0.887), 8, 2e-4),
    ("wider-s2", "twice the hidden size",
     (1.341, 1.118, 1.004, 0.949, 0.921, 0.903, 0.896, 0.901), 8, 2e-4),
    ("low-lr", "wider, a third of the lr", (), 8, 7e-5),
)


def timeline():
    """[(time, event)] in order, and the start time of each run."""
    rng = random.Random(7)
    events, starts, now = [], {}, BASE

    def add(kind, run, when=None, **fields):
        event = dict(event=kind, time=round(now if when is None else when, 3), **fields)
        if run:
            event["run"] = run
        events.append((event["time"], event))

    add("session", None, **SESSION)
    for name, desc, _, epochs, _ in RUNS:
        add("run_start", name, planned=True, epochs=epochs, desc=desc)
    for name, desc, losses, epochs, lr in RUNS:
        if not losses:  # the last one is trained too, so the live demo ends with everything done
            losses = (1.190, 1.008, 0.925, 0.884, 0.861, 0.851, 0.846, 0.849)
        now += 4
        starts[name] = now
        add("run_start", name, epochs=epochs, steps_per_epoch=SPE, desc=desc)
        tokens = 0
        for epoch, loss in enumerate(losses, 1):
            seconds = EPOCH_SECONDS * (0.97 + 0.06 * rng.random())
            begin = now
            mem = {"mps": int((10.6 + 1.4 * rng.random()) * 2**30)}
            for i in range(1, 40):
                add("step", name, when=begin + seconds * i / 40, step=(epoch - 1) * SPE + SPE * i // 40,
                    tokens=tokens + SPE * BATCH_TOKENS * i // 40, mem=mem,
                    metrics={"train_loss": round(loss * 1.05, 3)})
            if name == "wider-s1" and epoch == 2:
                add("note", name, when=begin + seconds * 0.5, text="gradient norm spike, clipped")
            now = begin + seconds
            tokens += SPE * BATCH_TOKENS
            add("epoch", name, epoch=epoch, step=epoch * SPE, duration=round(seconds, 1), tokens=tokens,
                mem=mem, metrics={"val_loss": loss, "train_loss": round(loss * (1.14 - 0.035 * epoch), 3),
                                  "lr": lr * (1 - (epoch - 1) / epochs)})
        now += 1
        if len(losses) < epochs:
            add("run_end", name, status="early_stop", reason="no improvement for 2 epochs")
        else:
            add("run_end", name, status="done")
    events.sort(key=lambda x: x[0])
    return events, starts


def system(at):
    """Invented RAM and swap readings that depend only on the simulated time."""
    history = History()
    for k in range(7, -1, -1):
        rng = random.Random(int((at - BASE) / 20) - k)
        history.add({"ram": (20.6 + 1.6 * rng.random(), 32.0), "swap": (1.0 + 0.4 * rng.random(), 4.0)})
        history.record("mps", (10.6 + 1.4 * rng.random()) / 32)
    return history


def moment(starts):
    """The instant --snapshot shows: three runs over, the fourth in its fourth epoch."""
    return starts["wider-s2"] + 3.42 * EPOCH_SECONDS
