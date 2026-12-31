"""CPU batch-1 measurements. Includes decoding, preprocessing and top-3 extraction."""
import json
import statistics
import torch
from config import DATA, ROOT
from model import load_model
from predict import predict


def main():
    torch.set_num_threads(2)
    model, state = load_model()
    files = sorted((DATA / "demo").glob("*.jpg"), key=lambda p: p.stem.split("_")[::-1])[:20]
    items = [(path.read_bytes(), path.name) for path in files]
    predict(model, state, *items[0])
    values = [predict(model, state, *item)["latency_ms"] for _ in range(3) for item in items]
    result = dict(files=[p.name for p in files], repeats=3, warmups=1, batch=1, threads=2,
                  samples_ms=values, mean_ms=statistics.mean(values),
                  median_ms=statistics.median(values), max_ms=max(values))
    out = ROOT / "results" / "cpu.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"n={len(values)} mean={result['mean_ms']:.2f} median={result['median_ms']:.2f} ms")


if __name__ == "__main__":
    main()
