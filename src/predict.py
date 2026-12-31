"""Command-line and HTTP inference both use this function."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

from PIL import Image, UnidentifiedImageError
import torch

from config import CLASSES, LABELS, WEIGHTS
from model import load_model, preprocess

MAX_BYTES = 10 * 1024 * 1024
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}


def decode(raw, filename):
    if not raw:
        raise ValueError("图片为空，请重新选择。")
    if len(raw) > MAX_BYTES:
        raise ValueError("图片超过 10 MB，请压缩后再试。")
    expected = FORMATS.get(Path(filename).suffix.lower())
    if not expected:
        raise ValueError("仅支持 JPG、PNG 或 WebP 图片。")
    try:
        with Image.open(BytesIO(raw), formats=list(set(FORMATS.values()))) as img:
            if img.format != expected:
                raise ValueError("扩展名与图片格式不一致。")
            if img.width * img.height > 16_000_000 or getattr(img, "is_animated", False):
                raise ValueError("请使用 1600 万像素以内的静态图片。")
            img.load()
            return preprocess(img)
    except (OSError, UnidentifiedImageError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("图片损坏或格式无效，请重新选择。") from exc


def top_three(probabilities):
    scores, indices = probabilities.topk(3)
    return [dict(label=CLASSES[i], name=LABELS[CLASSES[i]], score=float(s))
            for s, i in zip(scores.tolist(), indices.tolist())]


@torch.inference_mode()
def predict(model, state, raw, filename):
    start = perf_counter()
    image = decode(raw, filename)
    probs = model(image.unsqueeze(0)).softmax(1)[0]
    top3 = top_three(probs)
    return dict(prediction=top3[0]["label"], name=top3[0]["name"], confidence=top3[0]["score"],
                top3=top3, latency_ms=round((perf_counter() - start) * 1000, 2),
                model_version=f"TerraCNN / {state['experiment']} / {state['best']['epoch']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    network, meta = load_model(args.checkpoint)
    with args.image.open("rb") as fp:
        result = predict(network, meta, fp.read(MAX_BYTES + 1), args.image.name)
    print(json.dumps(result, indent=2, ensure_ascii=False))
