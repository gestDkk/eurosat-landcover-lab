"""Run after preparing the dataset, training all runs and evaluating the winner."""
from io import BytesIO
import json
from pathlib import Path
import sys
import unittest

from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from app import create_app
from config import DATA, ROOT, WEIGHTS
from model import load_model
from predict import predict
from train import EXPERIMENTS, rank


class Verification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()
        cls.file = DATA / "demo" / "River_1333.jpg"
        cls.raw = cls.file.read_bytes()

    def send(self, data, name):
        resp = self.client.post("/predict", data={"image": (BytesIO(data), name)})
        resp.request.input_stream.close()
        return resp

    def test_routes(self):
        with self.client.get("/") as response:
            self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.get("/health").json["status"], "ok")
        self.assertEqual(len(self.client.get("/model-info").json["labels"]), 6)
        self.assertEqual(self.client.get("/examples/unlisted.jpg").status_code, 404)

    def test_model_and_api_match_even_if_renamed(self):
        model, state = load_model()
        result = predict(model, state, self.raw, self.file.name)
        out = self.send(self.raw, "anonymous.jpg").json
        self.assertEqual(out["top3"], result["top3"])
        self.assertEqual(len(out["top3"]), 3)
        self.assertGreater(out["latency_ms"], 0)

    def test_valid_formats(self):
        for name, fmt in [("field.png", "PNG"), ("other.webp", "WEBP"), ("pic.JPEG", "JPEG")]:
            io = BytesIO()
            with Image.open(self.file) as im:
                im.save(io, fmt)
            self.assertEqual(self.send(io.getvalue(), name).status_code, 200)

    def test_bad_input_and_recovery(self):
        self.assertEqual(self.client.post("/predict").status_code, 400)
        for body, name, status in [(b"", "empty.jpg", 400), (b"text", "bad.jpg", 400),
                                   (self.raw, "renamed.png", 400), (self.raw, "noext", 400),
                                   (b"x", "a.txt", 400), (bytes(12 * 1024**2), "large.jpg", 413)]:
            response = self.send(body, name)
            self.assertEqual(response.status_code, status)
            self.assertIn("error", response.json)
        self.assertEqual(self.send(self.raw, "retry.jpg").status_code, 200)

    def test_missing_model(self):
        with self.assertRaises(FileNotFoundError):
            create_app(ROOT / "models" / "missing.pth")

    def test_evidence(self):
        records = []
        for name in EXPERIMENTS:
            log = EventAccumulator(str(ROOT / "runs" / name)).Reload()
            record = json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))
            self.assertEqual(record["best"], max(record["history"], key=rank))
            records.append(record)
            for tag in ("Loss/train", "Loss/val", "Accuracy/train", "Accuracy/val", "LearningRate"):
                series = log.Scalars(tag)
                self.assertEqual(len(series), len(record["history"]))
                for item, row in zip(series, record["history"]):
                    self.assertEqual(item.step, row["epoch"])
                    self.assertAlmostEqual(item.value, row[tag], places=6)
        best = max(records, key=lambda r: rank(r["best"]))["config"]["experiment"]
        self.assertEqual(WEIGHTS.read_bytes(), (ROOT / "models" / f"{best}.pth").read_bytes())
        scores = json.loads((ROOT / "results/test.json").read_text(encoding="utf-8"))
        self.assertEqual(scores["experiment"], best)
        self.assertEqual(scores["correct"], sum(row[i] for i, row in enumerate(scores["matrix"])))
        self.assertEqual(sum(map(sum, scores["matrix"])), scores["total"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
