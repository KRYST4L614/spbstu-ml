import io
import json
import os
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
STORAGE = Path(os.environ.get("VIZWIZ_STORAGE", "D:/VizWiz_storage"))
DATA_DIR = STORAGE / "data"
MODELS_DIR = STORAGE / "models"
EXT_DIR = STORAGE / "external"
ART_DIR = ROOT / "artifacts"

CAPTIONS_CSV = ART_DIR / "captions.csv"
PREDS_DIR = ART_DIR / "preds"

HUMAN_JSON = EXT_DIR / "annotations" / "annotations" / "val.json"

META_COLUMNS = ["id", "filename", "question", "answers", "answer_type", "answerable", "blip_caption_beam_5"]


def parquet_files():
    files = sorted(DATA_DIR.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files in {DATA_DIR}")
    return files


def load_meta():
    return pd.concat([pd.read_parquet(f, columns=META_COLUMNS) for f in parquet_files()], ignore_index=True)


def iter_image_batches(batch_size):
    for f in parquet_files():
        for batch in pq.ParquetFile(f).iter_batches(batch_size=batch_size, columns=["id", "image"]):
            ids = batch.column("id").to_pylist()
            images = [bytes_to_image(x["bytes"]) for x in batch.column("image").to_pylist()]
            yield ids, images


def load_human_captions():
    data = json.loads(HUMAN_JSON.read_text(encoding="utf-8"))
    names = {img["id"]: img["file_name"] for img in data["images"]}
    captions = {}
    for ann in data["annotations"]:
        if not ann["is_rejected"] and not ann.get("is_precanned", False) and ann["caption"].strip():
            captions.setdefault(names[ann["image_id"]], []).append(" ".join(ann["caption"].split()))
    return captions


def save_preds(name, df, captions, split="test"):
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"id": df["id"].to_numpy(), "filename": df["filename"].to_numpy(), "caption": captions})
    out.to_csv(PREDS_DIR / f"{name}_{split}.csv", index=False)


def bytes_to_image(data):
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", str(text).lower())


def get_device(cpu=False):
    return torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
