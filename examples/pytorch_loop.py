"""A plain PyTorch loop on random data. Needs torch.

    python examples/pytorch_loop.py          # writes runs.jsonl
    epochwatch runs.jsonl                    # in another terminal
"""
import time

import torch
from torch import nn

from epochwatch import Logger

EPOCHS, STEPS, BATCH = 8, 200, 64


def train(name, hidden, lr, log):
    model = nn.Sequential(nn.Linear(16, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    weights = torch.linspace(-1, 1, 16).unsqueeze(1)
    step = seen = 0
    with log.run(name, epochs=EPOCHS, steps_per_epoch=STEPS, desc=f"hidden={hidden}") as run:
        for epoch in range(1, EPOCHS + 1):
            total = 0.0
            for _ in range(STEPS):
                x = torch.randn(BATCH, 16)
                loss = loss_fn(model(x), x @ weights)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                step += 1
                seen += BATCH
                total += loss.item()
                run.step(step, train_loss=loss.item(), samples=seen)
                time.sleep(0.005)  # slow enough to watch
            with torch.no_grad():
                x = torch.randn(1024, 16)
                val = loss_fn(model(x), x @ weights).item()
            run.epoch(epoch, step=step, samples=seen, val_loss=val, train_loss=total / STEPS, lr=lr)


if __name__ == "__main__":
    torch.manual_seed(0)
    with Logger("runs.jsonl") as log:
        log.plan("small", epochs=EPOCHS)
        log.plan("wide", epochs=EPOCHS)
        train("small", hidden=8, lr=1e-3, log=log)
        train("wide", hidden=64, lr=1e-3, log=log)
