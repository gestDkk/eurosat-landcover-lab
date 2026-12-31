"""Local Flask server. No upload is written to disk."""
import argparse
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
import torch
from werkzeug.exceptions import RequestEntityTooLarge

from config import CLASSES, DATA, LABELS, ROOT, SIZE, WEIGHTS
from model import load_model
from predict import MAX_BYTES, predict

FRONT = ROOT / "frontend"


def create_app(checkpoint=WEIGHTS):
    app = Flask(__name__, static_folder=str(FRONT), static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 64 * 1024
    app.json.ensure_ascii = False
    torch.set_num_threads(2)
    model, state = load_model(checkpoint)
    demo = DATA / "demo"
    examples = [path.name for c in CLASSES for path in sorted(demo.glob(f"{c}_*.jpg"))[:1]]

    @app.get("/")
    def index():
        return send_from_directory(FRONT, "index.html")

    @app.get("/health")
    def health():
        return jsonify(status="ok", model=state["model"])

    @app.get("/model-info")
    def info():
        return jsonify(model=state["model"], device="CPU", size=SIZE, labels=LABELS,
                       experiment=state["experiment"], epoch=state["best"]["epoch"],
                       parameters=state["params"], examples=examples)

    @app.get("/examples/<name>")
    def example(name):
        if name not in examples:
            return jsonify(error="找不到对应的图块。"), 404
        return send_from_directory(demo, name)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return jsonify(error="图片超过 10 MB，请压缩后再试。"), 413

    @app.post("/predict")
    def classify():
        upload = request.files.get("image")
        if not upload or not upload.filename:
            return jsonify(error="请先选择一张图片。"), 400
        raw = upload.stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            return too_large(None)
        try:
            return jsonify(predict(model, state, raw, upload.filename))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except RuntimeError:
            app.logger.exception("Model inference failed")
            return jsonify(error="模型暂时无法计算，请稍后重试。"), 500

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    create_app(args.checkpoint).run(host=args.host, port=args.port, debug=False)
