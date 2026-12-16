import argparse
import json
import shutil

import numpy as np
import pandas as pd
import torch
from pycocoevalcap.cider.cider import Cider

from common import CAPTIONS_CSV, get_device, load_human_captions, tokenize
from metrics import _prep, diversity, text_metrics

from . import CHECKPOINT, TUNED_CHECKPOINT, TUNING_DIR
from .data import load_pixels
from .model import load_model
from .train import predict


def describe_run(directory):
    history = json.loads((directory / "train_history.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    if not checkpoint["args"]["block_repeated_trigrams"]:
        raise ValueError(f"{directory.name} used a different validation decoder")
    return dict(name=directory.name, epochs=len(history), best_epoch=checkpoint["epoch"],
                validation_cider=checkpoint["val_cider"], settings=checkpoint["args"])


def measure(captions, references):
    words = [tokenize(text) for text in captions]
    trigrams = [list(zip(tokens, tokens[1:], tokens[2:])) for tokens in words]
    repeated = sum(len(items) != len(set(items)) for items in trigrams)
    scores = text_metrics(captions, references)
    scores.update(diversity(captions), repeat_trigram_rate=repeated / len(captions))
    _, contribution = Cider().compute_score(_prep(references), _prep(captions))
    return scores, contribution


def main():
    parser = argparse.ArgumentParser(description="Select a scratch-model run on validation CIDEr and compare it on test")
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    folders = {entry.name: entry for entry in TUNING_DIR.iterdir() if entry.is_dir()}
    if any(name not in folders for name in args.runs):
        parser.error("Unknown tuning run")
    ranking = sorted((describe_run(folders[name]) for name in args.runs),
                     key=lambda row: row["validation_cider"], reverse=True)
    winner = ranking[0]
    chosen = folders[winner["name"]] / "model.pt"

    df = pd.read_csv(CAPTIONS_CSV)
    test = df[df.split.eq("test")].reset_index(drop=True)
    human = load_human_captions()
    matched = [i for i, filename in enumerate(test.filename) if filename in human]
    refs = [human[test.filename.iloc[i]] for i in matched]
    all_pixels = load_pixels(df.id.tolist())
    pixels = all_pixels[df.split.eq("test").to_numpy()]
    del all_pixels
    device = get_device()
    results = {}
    contributions = {}
    predictions = test[["id", "filename"]].copy()
    predictions["human_captions"] = [" | ".join(human.get(name, [])) for name in test.filename]
    for label, path in (("original", CHECKPOINT), ("tuned", chosen)):
        model, tokenizer = load_model(path, device)
        captions = predict(model, pixels, tokenizer, device, block_repeated_trigrams=True)
        del model
        predictions[label] = captions
        results[label], contributions[label] = measure([captions[i] for i in matched], refs)

    paired = contributions["tuned"] - contributions["original"]
    sample = np.random.default_rng(42).integers(len(paired), size=(5000, len(paired)))
    lo, hi = np.quantile(paired[sample].mean(axis=1), [.025, .975])
    summary = dict(ranking=ranking, selected=winner["name"], n_test=len(test), n_human=len(matched),
                   decoder="greedy with repeated token trigrams blocked", scores=results,
                   paired_cider_delta=float(paired.mean()), paired_cider_95_ci=[float(lo), float(hi)])

    predictions.to_csv(TUNING_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig")
    (TUNING_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary = TUNED_CHECKPOINT.with_suffix(".pt.tmp")
    shutil.copyfile(chosen, temporary)
    temporary.replace(TUNED_CHECKPOINT)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
