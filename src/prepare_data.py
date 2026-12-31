"""Rebuild a deterministic subset from Zenodo, or check the included offline copy."""
import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

from config import ARCHIVE, CLASSES, DATA, LABELS, MANIFEST, ROOT, SEED, SIZE, SPLITS

URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
DIGEST = "b4f5b234ecb7d7ff9c6cddb046543b4717c53fd6e9815be6c0e80cc614f51b90"


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Filter:
    """Reject invalid images, duplicate pixels and near-identical thumbnails."""

    def __init__(self):
        self.pixels = set()
        self.bands = defaultdict(list)
        self.rejected = Counter(invalid=0, exact=0, near=0)

    def inspect(self, raw):
        try:
            with Image.open(io.BytesIO(raw)) as img:
                if img.format != "JPEG" or img.size != (SIZE, SIZE) or img.mode != "RGB":
                    raise ValueError("Expected 64x64 RGB JPEG")
                digest = sha(img.tobytes())
                thumb = np.array(img.resize((16, 16), Image.Resampling.BOX), dtype=np.int16)
                gray = np.array(img.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
                code = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "big")
        except (OSError, ValueError):
            self.rejected["invalid"] += 1
            return None
        if digest in self.pixels:
            self.rejected["exact"] += 1
            return None
        # At distance <= 2 at least one of the 3 bands of the dHash must match.
        keys = [(0, code >> 42), (1, (code >> 21) & 0x1fffff), (2, code & 0x1fffff)]
        for key in keys:
            for old, prev in self.bands[key]:
                if (code ^ old).bit_count() <= 2 and np.abs(thumb - prev).mean() <= 3:
                    self.rejected["near"] += 1
                    return None
        for key in keys:
            self.bands[key].append((code, thumb))
        self.pixels.add(digest)
        return digest, f"{code:016x}"


def prepare(path):
    if not path.exists():
        print(f"Downloading {URL}", flush=True)
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=180) as inp, partial.open("wb") as out:
            shutil.copyfileobj(inp, out)
        if sha(partial.read_bytes()) != DIGEST:
            raise ValueError("Incomplete download. Retry or use --archive.")
        partial.replace(path)
    if sha(path.read_bytes()) != DIGEST:
        raise ValueError("Unexpected source archive. Check Zenodo record 7711810.")
    DATA.mkdir(exist_ok=True)
    rng, seen = random.Random(SEED), Filter()
    rows, counts = [], {}
    order = [s for s, size in SPLITS.items() for _ in range(size)]
    with ZipFile(path) as src, ZipFile(ARCHIVE, "w") as dest:
        names = sorted(x for x in src.namelist() if x.endswith(".jpg"))
        for label in CLASSES:
            pool = [x for x in names if PurePosixPath(x).parent.name == label]
            counts[label] = len(pool)
            rng.shuffle(pool)
            accepted = 0
            for name in pool:
                raw = src.read(name)
                info = seen.inspect(raw)
                if not info:
                    continue
                split = order[accepted]
                leaf = PurePosixPath(name).name
                entry = f"{label}/{leaf}"
                dest.writestr(ZipInfo(entry), raw)
                rows.append(dict(file=entry, label=label, name_zh=LABELS[label], split=split,
                                 sha256=sha(raw), pixel_sha256=info[0], dhash=info[1], source=name))
                if split == "demo" or accepted < 2:
                    folder = DATA / ("demo" if split == "demo" else "samples")
                    folder.mkdir(exist_ok=True)
                    (folder / leaf).write_bytes(raw)
                accepted += 1
                if accepted == len(order):
                    break
            if accepted != len(order):
                raise ValueError(f"Insufficient clean images for {label}")
    with MANIFEST.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    audit = dict(url=URL, sha256=DIGEST, total_images=len(names), eligible=counts, seed=SEED,
                 accepted=len(rows), excluded=seen.rejected, per_class=SPLITS,
                 manifest_sha256=sha(MANIFEST.read_bytes()))
    (DATA / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


def verify():
    audit = json.loads((DATA / "audit.json").read_text(encoding="utf-8"))
    if sha(MANIFEST.read_bytes()) != audit["manifest_sha256"]:
        raise ValueError("Manifest checksum mismatch")
    freq, seen = Counter(), Filter()
    with ZipFile(ARCHIVE) as archive, MANIFEST.open(encoding="utf-8-sig") as fp:
        for r in csv.DictReader(fp):
            raw = archive.read(r["file"])
            if sha(raw) != r["sha256"] or seen.inspect(raw) != (r["pixel_sha256"], r["dhash"]):
                raise ValueError(f"Duplicate or corrupt tile: {r['file']}")
            if r["file"].split("/")[0] != r["label"]:
                raise ValueError("Label mismatch")
            if r["split"] == "demo" and (DATA / "demo" / Path(r["file"]).name).read_bytes() != raw:
                raise ValueError("Demo file mismatch")
            freq[r["label"], r["split"]] += 1
        if len(archive.namelist()) != sum(freq.values()):
            raise ValueError("Unexpected archive members")
    if freq != {(c, s): n for c in CLASSES for s, n in SPLITS.items()}:
        raise ValueError("Unexpected split counts")
    print(f"OK: {sum(freq.values())} unique images, {len(CLASSES)} classes. Per class: {SPLITS}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ROOT / "EuroSAT_RGB.zip")
    parser.add_argument("--rebuild", action="store_true", help="Resample from original release")
    args = parser.parse_args()
    if args.rebuild or not ARCHIVE.is_file() or not MANIFEST.is_file():
        prepare(args.archive)
    verify()
