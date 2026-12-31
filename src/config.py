"""Shared paths, class order and sampling plan."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
MANIFEST = DATA / "dataset_manifest.csv"
ARCHIVE = DATA / "tiles.zip"
LABELS = {
    "AnnualCrop": "一年生作物",
    "Forest": "森林",
    "Industrial": "工业区",
    "Residential": "住宅区",
    "River": "河流",
    "SeaLake": "海洋与湖泊",
}
CLASSES = list(LABELS)
SPLITS = {"train": 560, "val": 120, "test": 120, "demo": 6}
SEED = 2027
SIZE = 64
WEIGHTS = ROOT / "models" / "best_model.pth"
