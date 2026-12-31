"""Evaluate a selected checkpoint on the untouched test split."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import CLASSES, MANIFEST, WEIGHTS
from model import load_model, Tiles
from predict import top_three


@torch.inference_mode()
def evaluate(path):
    torch.set_num_threads(4)
    model, state = load_model(path)
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != state["manifest_sha256"]:
        raise ValueError("Checkpoint and manifest do not match")
    data = Tiles("test")
    probs = torch.cat([model(x).softmax(1) for x, _ in DataLoader(data, batch_size=64)])
    matrix = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.int64)
    records = []
    for row, p in zip(data.rows, probs):
        top = top_three(p)
        label = row["label"]
        matrix[CLASSES.index(label), int(p.argmax())] += 1
        item = {"file": row["file"], "truth": label}
        for i, cls in enumerate(top, 1):
            item[f"top{i}"] = cls["label"]
            item[f"p{i}"] = cls["score"]
        records.append(item)
    tp = matrix.diagonal().double()
    precision = tp / matrix.sum(0).clamp_min(1)
    recall = tp / matrix.sum(1).clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    hits = sum(r["truth"] in (r["top1"], r["top2"], r["top3"]) for r in records)
    scores = dict(experiment=state["experiment"], epoch=state["best"]["epoch"],
                  model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  total=len(data), correct=int(tp.sum()), top1=float(tp.sum()) / len(data),
                  top3=hits / len(data), top3_count=hits, precision=float(precision.mean()),
                  recall=float(recall.mean()), f1=float(f1.mean()), classes=CLASSES,
                  class_f1=f1.tolist(), matrix=matrix.tolist())
    out = path.resolve().parents[1] / "results"
    out.mkdir(exist_ok=True)
    stem = "test" if path.name == "best_model.pth" else f"test_{path.stem}"
    (out / f"{stem}.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    with (out / f"{stem}_predictions.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print(f"{state['experiment']} epoch {scores['epoch']}, {int(tp.sum())}/{len(data)} correct")
    for key in ("top1", "top3", "precision", "recall", "f1"):
        print(f"{key:12} {scores[key]:.4%}")
    print("Rows: actual. Columns: prediction.", CLASSES)
    print(matrix.numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    evaluate(parser.parse_args().checkpoint)
