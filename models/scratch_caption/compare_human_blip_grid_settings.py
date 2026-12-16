import json

import pandas as pd

from common import CAPTIONS_CSV, get_device, load_human_captions

from . import ARCHITECTURE_DIR, HUMAN_BLIP_GRID_SETTINGS_DIR, VIZWIZ_VALIDATION_GRID_DIR
from .compare_tuning import describe_run, measure
from .data import load_pixels
from .model import load_model
from .train import predict


def main():
    output = HUMAN_BLIP_GRID_SETTINGS_DIR
    run = describe_run(output)
    if run["epochs"] != run["settings"]["epochs"] and (
        run["epochs"] - run["best_epoch"] != run["settings"]["patience"]
    ):
        raise ValueError("The training run has not finished")

    df = pd.read_csv(CAPTIONS_CSV)
    test = df[df.split.eq("test")]
    keys = ["id", "filename"]
    previous = pd.read_csv(ARCHITECTURE_DIR / "test_predictions.csv", keep_default_na=False)
    blip = pd.read_csv(VIZWIZ_VALIDATION_GRID_DIR / "test_predictions.csv", keep_default_na=False)
    comparison = test[keys].merge(
        previous[keys + ["transformer_grid5"]],
        on=keys, validate="one_to_one",
    ).merge(
        blip[keys + ["selected_caption"]],
        on=keys, validate="one_to_one",
    ).rename(columns={"transformer_grid5": "previous_human", "selected_caption": "blip_grid_winner"})
    if len(comparison) != len(test):
        raise ValueError("The saved test predictions use a different split")

    device = get_device()
    model, tokenizer = load_model(output / "model.pt", device)
    pixels = load_pixels(df.id.tolist())[test.index.to_numpy()]
    captions = predict(model, pixels, tokenizer, device, block_repeated_trigrams=True)
    comparison = comparison.merge(test[keys].assign(new_human=captions), on=keys, validate="one_to_one")

    human = load_human_captions()
    eligible = comparison[comparison.filename.isin(human)]
    references = [human[name] for name in eligible.filename]
    scores = {
        column: measure(eligible[column].tolist(), references)[0]
        for column in ("previous_human", "new_human", "blip_grid_winner")
    }
    results = dict(reference_source="VizWiz-Captions", n_test=len(test), n_human=len(eligible),
                   decoder="greedy with token trigram blocking", training=run, scores=scores)
    comparison.assign(human_captions=comparison.filename.map(
        lambda name: " | ".join(human.get(name, [])),
    )).to_csv(output / "test_predictions.csv", index=False)
    (output / "results_test.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
