# epochwatch

A terminal dashboard for training runs: your code appends one JSON line per event, `epochwatch` draws it.

![epochwatch demo](docs/demo.gif)

It shows runs with progress and best metric, a braille loss chart, the epoch table, a summary,
an event stream and a status bar with memory and time left. View only, no input.
Python 3.10+, no dependencies, macOS and Linux.

## Install

```sh
pipx install git+https://github.com/FurkanKozmac/epochwatch
epochwatch --demo      # a simulated session, about 100 s per loop (Ctrl+C to quit)
```

To use `Logger`, `epochwatch` must also be importable by your training code. Inside that
environment: `pip install git+https://github.com/FurkanKozmac/epochwatch`.

## 30-second example

```python
from epochwatch import Logger

log = Logger("runs.jsonl")
with log.run("augmented", epochs=8, steps_per_epoch=500) as run:
    for epoch in range(1, 9):
        ...  # train; call run.step(global_step) as often as you like
        run.epoch(epoch, val_loss=0.97, train_loss=1.02, lr=1e-4)
```

```sh
epochwatch runs.jsonl
```

Leaving the `with` block writes `run_end`. If it is left by an exception, the run is marked
failed with the exception's type, and the exception continues. `run.early_stop("reason")` marks
an early stop. Without the context manager: `log.run_start`, `log.epoch(run="augmented", epoch=3, ...)`,
`log.run_end`. Use `log.plan("low-lr", epochs=8)` to show a run before it starts.

`Logger(path, step_every=10)` writes only every 10th `step` call, to keep the file small.
Every written line is flushed. See `examples/pytorch_loop.py` and `examples/hf_callback.py`.

## Header

Describe the model once per file and the viewer shows a header block with it:

```python
log.session(model="tiny-transformer", params=124_000_000, trainable_params=1_900_000,
            adapter="LoRA r8", device="mps", dtype="float16", batch=16, lr=3e-4, dataset=8000)
# or let it count params and trainable_params from a torch module:
log.session_from_model(model, device="mps", batch=16)
```

Every field is optional, and a missing one is left out. `dataset` is the number of examples,
`notes` is free text. Without a session event, in windows under 75 columns, or under 20 rows,
the header is a single line. torch is not imported by `Logger`.

## Hugging Face Trainer

Copy [`examples/hf_callback.py`](examples/hf_callback.py) into your project:

```python
"""A Hugging Face Trainer callback that writes epochwatch events. Copy it into your project.

    trainer = Trainer(..., callbacks=[EpochwatchCallback("baseline")])

Use an evaluation strategy of "epoch" to get val_loss. Trainer has no hook for a crash, so a
failed run gets no run_end; the viewer shows it as "stopped" once its process is gone.
"""
from epochwatch import Logger

try:
    from transformers import TrainerCallback
except ImportError:  # transformers is not a dependency of epochwatch
    TrainerCallback = object


class EpochwatchCallback(TrainerCallback):
    def __init__(self, run, path=None, desc=None):
        self.run, self.desc = run, desc
        self.log = Logger(path)
        self.last = {}  # latest train loss and learning rate

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        epochs = int(args.num_train_epochs) or None
        steps = state.max_steps // epochs if epochs and state.max_steps else None
        self.log.run_start(self.run, epochs=epochs, steps_per_epoch=steps, desc=self.desc)

    def on_step_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.log.step(self.run, state.global_step)

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        if "loss" in logs:
            self.last["train_loss"] = logs["loss"]
        if "learning_rate" in logs:
            self.last["lr"] = logs["learning_rate"]

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not state.is_world_process_zero or not metrics or state.epoch is None:
            return
        values = {("val_loss" if k == "eval_loss" else k[5:]): v for k, v in metrics.items()
                  if k.startswith("eval_") and isinstance(v, (int, float))
                  and not k.endswith(("_runtime", "_per_second"))}
        values.update(self.last)
        if abs(state.epoch - round(state.epoch)) < 1e-6:
            self.log.epoch(self.run, round(state.epoch), step=state.global_step, **values)
        else:
            self.log.eval(self.run, epoch=state.epoch, step=state.global_step, **values)

    def on_train_end(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        early = state.epoch is not None and state.epoch < args.num_train_epochs - 0.01
        self.log.run_end(self.run, status="early_stop" if early else "done")
```

## Why zero dependencies

`Logger` runs inside your training process. With nothing to install but the standard library, it
cannot upgrade, pin or conflict with anything your training environment relies on (torch,
transformers, numpy). The viewer installs just as cleanly on a remote machine, and there is
little to audit. torch is used only if your code already imported it, to read MPS memory.

## Event file

One JSON object per line. Every event has `event` and `time` (unix seconds); all but `note` and
`session` need `run`. Unknown fields are ignored, and so are broken lines.

| `event` | fields (`?` = optional) |
|---|---|
| `run_start` | `epochs?`, `steps_per_epoch?`, `desc?`, `planned?`, `resume?`, `pid?`, `host?` |
| `epoch` | `epoch`, `metrics{}`, `step?`, `duration?`, `tokens?`, `samples?`, `mem?` |
| `step` | `step`, `epoch?`, `metrics{}?`, `tokens?`, `samples?`, `mem?` |
| `eval` | `epoch` or `step`, `metrics{}` (a validation between epochs) |
| `run_end` | `status?` (`done`, `early_stop`, `failed`), `reason?` |
| `note` | `text`, `run?` |
| `session` | `model?`, `params?`, `trainable_params?`, `adapter?`, `device?`, `dtype?`, `batch?`, `lr?`, `dataset?`, `notes?` |

- `step` counts from the start of the run; `tokens` and `samples` are running totals.
- Without `duration`, epoch time comes from the timestamps.
- `mem` is `{"mps": bytes}`; `Logger` adds it when torch is already imported and MPS is available.
- `val_loss` is ranked by default; `train_loss` and `lr` get their own table columns.
- A run with no `run_end` whose process (same `host`) is gone shows as "stopped".
- Only `step`'s latest value is used; history comes from `epoch` and `eval`.

## Options

```
epochwatch [files...]            default: $EPOCHWATCH_FILE, else runs.jsonl
  --metric NAME --mode min|max   mode is guessed from the name (acc, f1, bleu, ... mean max)
  --ref RUN                      reference for the differences (default: first run)
  --group-by REGEX               group runs by the first capture (default: <group>-s<seed>)
  --accent HEX                   or EPOCHWATCH_ACCENT
  --config FILE.toml             see examples/epochwatch.toml
  --snapshot [--width N] [--height N]
  --demo [--speed N]             N simulated seconds per second (default 36)
  --demo-start SECONDS           open the demo this many simulated seconds in
  --version
```

Flags work on every supported Python. `--config` needs Python 3.11+ (`tomllib`), or the `tomli`
package installed next to epochwatch on 3.10 (`pipx inject epochwatch tomli`).

`NO_COLOR` is honoured. Without colour the chart marks the end of each line with a letter
(a number when runs are grouped).
When the output is not a terminal, one snapshot is printed.

## Groups and colours

Runs named `<group>-s<seed>` (`wide-s1`, `wide-s2`) share a colour family, one shade per seed, and the
legend names the group once (`wide  ── s1 ── s2`). The run
list, chart, legend, summary, events and epoch table use the same colour for a run. `--group-by`
replaces the pattern: `--group-by '^([a-z]+)_'` groups `lr_1` with `lr_2`. A run that does not
match is on its own. A pattern that begins with `-` needs the `=` form:
`--group-by='-(s\d+)$'`. `--accent` colours only the activity: spinners and the running run's line.

## Layout

| columns | shows |
|---|---|
| 140+ | runs, epochs and summary beside the chart; events; status bar (content stops at 160) |
| 110–139 | the same with a narrower chart |
| 75–109 | one column with a short chart |
| under 75 | run list and status bar |

When the window is short, events, epoch rows, the summary and then the chart give way.

## Limits

- Remaining time assumes future epochs take as long as recent ones, and is hidden unless every
  unfinished run has a planned number of epochs.
- GPU memory comes from `nvidia-smi` (all GPUs summed) or from the `mem` field for MPS.
- There are six colour families with three shades each; beyond that, colours repeat.

## Recording the GIF

[`demo.tape`](demo.tape) records about 15 s of the demo at 1400×800 with a dark theme, using
[vhs](https://github.com/charmbracelet/vhs):

```sh
brew install vhs
vhs demo.tape        # writes docs/demo.gif; `epochwatch` must be on PATH
```

## Development

```sh
python -m unittest
UPDATE_SNAPSHOTS=1 python -m unittest   # after a deliberate layout change
```

## License

License: MIT, see [LICENSE](LICENSE).
