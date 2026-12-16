import argparse
from collections import Counter

import numpy as np

from common import ART_DIR, CAPTIONS_CSV, load_meta, tokenize


def is_degenerate(caption, max_words):
    words = tokenize(caption)
    if len(words) < 2 or len(words) > max_words:
        return True
    return Counter(words).most_common(1)[0][1] >= 4


def split_ids(df, seed, val_frac, test_frac):
    rng = np.random.default_rng(seed)
    split = {}
    for _, group in df.groupby("answerable"):
        ids = rng.permutation(group["id"].to_numpy())
        n_val, n_test = round(len(ids) * val_frac), round(len(ids) * test_frac)
        split.update({i: "val" for i in ids[:n_val]})
        split.update({i: "test" for i in ids[n_val:n_val + n_test]})
        split.update({i: "train" for i in ids[n_val + n_test:]})
    return df["id"].map(split)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-words", type=int, default=20)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--test-frac", type=float, default=0.1)
    args = parser.parse_args()

    df = load_meta()
    df["caption"] = df["blip_caption_beam_5"].str.split().str.join(" ")
    bad = df["caption"].map(lambda c: is_degenerate(c, args.max_words))
    print(f"rows: {len(df)}, degenerate captions removed: {bad.sum()}")
    for c in df.loc[bad, "caption"].head(5):
        print("  ", c[:100])
    df = df[~bad].copy()

    df["split"] = split_ids(df, args.seed, args.val_frac, args.test_frac)
    df["answers"] = df["answers"].map(lambda a: "|".join(a))
    df = df[["id", "filename", "caption", "split", "answerable", "answer_type", "question", "answers"]]

    ART_DIR.mkdir(exist_ok=True)
    df.to_csv(CAPTIONS_CSV, index=False)
    print(df.groupby(["split", "answerable"]).size().unstack())
    print(f"saved {CAPTIONS_CSV}")


if __name__ == "__main__":
    main()
