import torch
from tqdm import tqdm

from common import iter_image_batches, load_meta
from prepare_data import is_degenerate, split_ids

from . import OUT_DIR
from .model import IMAGE_SIZE, image_array


def load_vizwiz_validation_splits():
    df = load_meta()[["id", "filename", "answerable", "blip_caption_beam_5"]]
    captions = df["blip_caption_beam_5"].fillna("").str.split().str.join(" ")
    usable = ~captions.map(lambda caption: is_degenerate(caption, max_words=20))
    df = df.loc[usable, ["id", "filename", "answerable"]].copy()
    df["caption"] = captions.loc[usable]
    df["split"] = split_ids(df, seed=42, val_frac=0.1, test_frac=0.1)
    return df.reset_index(drop=True)


def load_pixels(ids):
    cache = OUT_DIR / f"pixels_{IMAGE_SIZE}.pt"
    if cache.exists():
        stored = torch.load(cache, map_location="cpu", weights_only=True)
        if stored["ids"] == ids:
            return stored["pixels"]

    indexes = {image_id: position for position, image_id in enumerate(ids)}
    pixels = torch.empty((len(ids), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=torch.uint8)
    seen = set()
    with tqdm(total=len(ids), desc="Preparing pixels", unit="image") as progress:
        for batch_ids, images in iter_image_batches(32):
            for image_id, image in zip(batch_ids, images):
                if image_id in indexes:
                    pixels[indexes[image_id]] = torch.from_numpy(image_array(image))
                    seen.add(image_id)
                    progress.update()
    if seen != set(ids):
        raise ValueError(f"{len(ids) - len(seen)} split images are missing from the original dataset")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".pt.tmp")
    torch.save({"ids": ids, "pixels": pixels}, temporary)
    temporary.replace(cache)
    return pixels
