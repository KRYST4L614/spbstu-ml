import argparse
import json
import shutil
import subprocess
import sys
from itertools import product

import pandas as pd

from common import get_device

from . import VIZWIZ_VALIDATION_DIR, VIZWIZ_VALIDATION_GRID_DIR, VIZWIZ_VALIDATION_TUNING_DIR
from .compare_tuning import describe_run, measure
from .data import load_pixels, load_vizwiz_validation_splits
from .model import load_model
from .train import predict


def collect_runs(full_grid, train_missing):
    root = VIZWIZ_VALIDATION_TUNING_DIR
    rates, batches, dropouts = (
        ((0.0006, 0.001, 0.0015), (16, 32, 64), (0.10, 0.25, 0.40))
        if full_grid else ((0.0006, 0.0015), (32, 64), (0.25, 0.40))
    )
    runs = []
    combinations = list(product(rates, batches, dropouts))
    for index, (lr, batch_size, dropout) in enumerate(combinations, start=1):
        name = f"lr{lr:.4f}_batch{batch_size}_dropout{dropout:.2f}".replace(".", "")
        expected = dict(lr=lr, batch_size=batch_size, dropout=dropout, seed=42, epochs=24,
                        patience=6, beam=1, tokenizer="bpe", grid=5, decoder="transformer",
                        label_smoothing=0.1, caption_source="vizwiz_validation")
        directory = root / name
        if train_missing and not directory.exists():
            print(f"Training {index}/{len(combinations)}: {name}", flush=True)
            command = [sys.executable, "-u", "-m", "models.scratch_caption.train",
                       "--run-name", name, "--block-repeated-trigrams"]
            for key, value in expected.items():
                command.extend((f"--{key.replace('_', '-')}", str(value)))
            subprocess.run(command, check=True)
        run = describe_run(directory)
        settings = run["settings"]
        if any(settings[key] != value for key, value in expected.items()):
            raise ValueError(f"{name} does not match the grid settings")
        if run["epochs"] != settings["epochs"] and run["epochs"] - run["best_epoch"] != settings["patience"]:
            raise ValueError(f"{name} did not finish")
        runs.append(run)
    return runs


def main():
    parser = argparse.ArgumentParser(description="Rank VizWiz-validation-only runs and save the winner")
    parser.add_argument("--full-grid", action="store_true", help="Compare the 27 combinations")
    parser.add_argument("--train-missing", action="store_true")
    args = parser.parse_args()
    root = VIZWIZ_VALIDATION_GRID_DIR if args.full_grid else VIZWIZ_VALIDATION_TUNING_DIR
    runs = collect_runs(args.full_grid, args.train_missing)
    ranking = sorted(runs, key=lambda run: run["validation_cider"], reverse=True)
    winner = ranking[0]
    checkpoint = VIZWIZ_VALIDATION_TUNING_DIR / winner["name"] / "model.pt"
    df = load_vizwiz_validation_splits()
    test = df[df.split.eq("test")]
    original = pd.read_csv(VIZWIZ_VALIDATION_DIR / "test_predictions.csv", keep_default_na=False)
    reference_columns = ["id", "filename", "reference_caption"]
    predictions = test[["id", "filename", "caption"]].rename(columns={"caption": "reference_caption"})
    if not predictions.equals(original[reference_columns].astype(predictions.dtypes).set_axis(test.index)):
        raise ValueError("The original test split does not match this run")

    device = get_device()
    model, tokenizer = load_model(checkpoint, device)
    pixels = load_pixels(df.id.tolist())[test.index.to_numpy()]
    captions = predict(model, pixels, tokenizer, device, block_repeated_trigrams=True)
    references = predictions.reference_caption.tolist()
    tuned_scores, _ = measure(captions, references)
    original_scores, _ = measure(original.caption.tolist(), references)
    baseline = json.loads((VIZWIZ_VALIDATION_DIR / "results_test.json").read_text(encoding="utf-8"))
    results = dict(reference_source=baseline["reference_source"], decoder="greedy with token trigram blocking",
                   n_test=len(test), original_validation_cider=baseline["val_cider"],
                   ranking=ranking, selected=winner["name"], original_test=original_scores,
                   selected_test=tuned_scores)

    root.mkdir(parents=True, exist_ok=True)
    predictions.assign(original_caption=original.caption.to_numpy(), selected_caption=captions).to_csv(
        root / "test_predictions.csv", index=False)
    (root / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    temporary = root / "selected.pt.tmp"
    shutil.copyfile(checkpoint, temporary)
    temporary.replace(root / "selected.pt")
    for rank, run in enumerate(ranking, start=1):
        print(f"{rank} {run['name']} epoch {run['best_epoch']} CIDEr {run['validation_cider']:.4f}")
    print(json.dumps({key: value for key, value in results.items() if key != "ranking"}, indent=2))


if __name__ == "__main__":
    main()
