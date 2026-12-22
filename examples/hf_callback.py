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
