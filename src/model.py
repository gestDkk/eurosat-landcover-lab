"""One network and the same input transformation for training, scoring and serving."""
import csv
from io import BytesIO
from zipfile import ZipFile

from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision import transforms as T

from config import ARCHIVE, CLASSES, MANIFEST, SIZE, WEIGHTS

MEAN = [0.35, 0.38, 0.40]
STD = [0.20, 0.20, 0.20]
TRANSFORM = T.Compose([T.Resize((SIZE, SIZE), antialias=True), T.ToTensor(), T.Normalize(MEAN, STD)])


def preprocess(image):
    return TRANSFORM(ImageOps.exif_transpose(image).convert("RGB"))


class Tiles(Dataset):
    """Decode each selected image once and keep the tensors in RAM."""
    def __init__(self, split):
        with MANIFEST.open(encoding="utf-8-sig") as fp:
            self.rows = [row for row in csv.DictReader(fp) if row["split"] == split]
        self.items = []
        with ZipFile(ARCHIVE) as archive:
            for row in self.rows:
                with Image.open(BytesIO(archive.read(row["file"]))) as img:
                    self.items.append((preprocess(img), CLASSES.index(row["label"])))
        self.augment = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        x, y = self.items[index]
        return (self.augment(x) if self.augment else x), y


class TerraCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for width in (16, 32, 64, 96):
            layers.extend([
                nn.Conv2d(channels, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            ])
            channels = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2),
                                  nn.Linear(channels, len(CLASSES)))

    def forward(self, x):
        return self.head(self.features(x))


def load_model(path=WEIGHTS):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["classes"], state["size"], state["mean"], state["std"]) != (CLASSES, SIZE, MEAN, STD):
        raise ValueError("模型类别或预处理配置与代码不匹配")
    model = TerraCNN()
    model.load_state_dict(state.pop("state_dict"))
    return model.eval(), state
