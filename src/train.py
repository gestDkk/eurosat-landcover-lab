"""Three controlled runs. Rank by validation accuracy, using validation loss to break ties."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms as T

from config import CLASSES, MANIFEST, ROOT, SEED, SIZE
from model import MEAN, STD, TerraCNN, Tiles

EXPERIMENTS = {
    "E1_base": (0.001, False),
    "E2_fast": (0.003, False),
    "E3_flip": (0.003, True),
}
BATCH = 64
LOSS = nn.CrossEntropyLoss()


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = count = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images.contiguous(memory_format=torch.channels_last))
            loss = LOSS(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            count += len(labels)
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
    return loss_sum / count, correct / count


def rank(row):
    return row["Accuracy/val"], -row["Loss/val"]


def experiment(name, train, val, output, epochs):
    lr, flip = EXPERIMENTS[name]
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    train.augment = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip()]) if flip else None
    # Separate shuffle RNG makes the order identical even with random flips.
    loader = DataLoader(train, batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    validation = DataLoader(val, batch_size=BATCH)
    model = TerraCNN().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-5)
    config = dict(experiment=name, seed=SEED, epochs=epochs, batch=BATCH, lr=lr, flip=flip,
                  classes=CLASSES, size=SIZE, mean=MEAN, std=STD, model="TerraCNN",
                  params=sum(p.numel() for p in model.parameters()),
                  manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
    history, best = [], None
    path = output / "models" / f"{name}.pth"
    print(f"\n{name}  lr={lr}  flip={flip}  params={config['params']}", flush=True)
    with SummaryWriter(str(output / "runs" / name)) as writer:
        for epoch in range(1, epochs + 1):
            started = perf_counter()
            tl, ta = run_epoch(model, loader, optimizer)
            vl, va = run_epoch(model, validation)
            metrics = {"Loss/train": tl, "Loss/val": vl, "Accuracy/train": ta,
                       "Accuracy/val": va, "LearningRate": optimizer.param_groups[0]["lr"]}
            for tag, value in metrics.items():
                writer.add_scalar(tag, value, epoch)
            writer.flush()
            row = {"epoch": epoch, **metrics}
            history.append(row)
            improved = best is None or rank(row) > rank(best)
            if improved:
                best = row
                torch.save({**config, "best": best, "state_dict": model.state_dict()}, path)
            schedule.step()
            print(f"{epoch:02d}/{epochs}  loss={tl:.4f}  acc={ta:.2%}  val_loss={vl:.4f}  "
                  f"val_acc={va:.2%}  {perf_counter()-started:.2f}s {'saved' if improved else ''}",
                  flush=True)
    record = dict(config=config, history=history, best=best)
    (output / "results" / f"{name}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--experiment", choices=[*EXPERIMENTS, "all"], default="all")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if any((output / folder).exists() and any((output / folder).iterdir())
           for folder in ("runs", "models", "results")):
        parser.error("Output already contains results. Use --output replay01 or another empty folder.")
    for folder in ("models", "results", "runs"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    train, val = Tiles("train"), Tiles("val")
    print(f"CPU | training: {len(train)} | validation: {len(val)} | seed {SEED}", flush=True)
    names = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    records = [experiment(name, train, val, output, args.epochs) for name in names]
    winner = max(records, key=lambda r: rank(r["best"]))
    name = winner["config"]["experiment"]
    shutil.copyfile(output / "models" / f"{name}.pth", output / "models" / "best_model.pth")
    summary = {"selected": name, "best": winner["best"], **winner["config"]}
    (output / "models" / "model_config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Selected {name} epoch {winner['best']['epoch']} -> models/best_model.pth")


if __name__ == "__main__":
    main()
