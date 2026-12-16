import argparse
import json
import math
import random
import re
import time

import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from common import CAPTIONS_CSV, get_device, load_human_captions, save_preds
from metrics import diversity, text_metrics
from models.transformer_decoder import PAD
from training import cosine_schedule, set_seed

from . import CHECKPOINT, TUNING_DIR, VIZWIZ_VALIDATION_DIR, VIZWIZ_VALIDATION_TUNING_DIR
from .data import load_pixels, load_vizwiz_validation_splits
from .model import ScratchCaptioner, caption_ids, load_model, train_tokenizer


@torch.inference_mode()
def predict(model, pixels, tokenizer, device, beam=1, block_repeated_trigrams=False):
    model.eval()
    captions = []
    for batch in pixels.split(64):
        captions.extend(model.predict(batch.to(device), tokenizer, beam, block_repeated_trigrams))
    return captions


def main():
    parser = argparse.ArgumentParser(description="Learn image captioning from raw pixels")
    parser.add_argument("--caption-source", choices=["human", "vizwiz_validation"], default="human")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--beam", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokenizer", choices=["bpe"], default="bpe")
    parser.add_argument("--run-name", help="Save a validation-only experiment under tuning/RUN_NAME")
    parser.add_argument("--comparison", choices=["tuning"], default="tuning")
    parser.add_argument("--grid", type=int, choices=[5], default=5)
    parser.add_argument("--decoder", choices=["transformer"], default="transformer")
    parser.add_argument("--block-repeated-trigrams", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.beam) < 1:
        parser.error("epochs, patience, batch size and beam size must be positive")
    if args.lr <= 0 or not 0 <= args.dropout < 1 or not 0 <= args.label_smoothing < 1:
        parser.error("Expected positive learning rate and dropout and smoothing in [0, 1)")
    if args.run_name and not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.run_name):
        parser.error("Run name must use lowercase letters, digits, hyphens or underscores")
    if args.block_repeated_trigrams and not args.run_name and args.beam != 1:
        parser.error("Use --beam 1 with --block-repeated-trigrams")
    vizwiz_only = args.caption_source == "vizwiz_validation"

    set_seed(args.seed)
    device = get_device(args.cpu)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if vizwiz_only:
        df = load_vizwiz_validation_splits()
        refs = {name: [caption] for name, caption in zip(df.filename, df.caption)}
        reference_source = "VizWiz_validation/blip_caption_beam_5"
    else:
        df = pd.read_csv(CAPTIONS_CSV)
        refs = load_human_captions()
        reference_source = "VizWiz-Captions"
    if not df.id.is_unique or not df.filename.is_unique:
        raise ValueError("An image appears more than once in the splits")
    train = df[df.split.eq("train") & df.filename.isin(refs)]
    val = df[df.split.eq("val") & df.filename.isin(refs)]
    test = df[df.split.eq("test")]
    train_refs = [refs[name] for name in train.filename]
    val_refs = [refs[name] for name in val.filename]
    if train.empty or val.empty or not test.filename.isin(refs).any():
        raise ValueError(f"Train, validation and test all need references from {reference_source}")

    if args.run_name:
        root = VIZWIZ_VALIDATION_TUNING_DIR if vizwiz_only else TUNING_DIR
        output = root / args.run_name
        output.mkdir(parents=True)
        checkpoint = output / "model.pt"
    elif vizwiz_only:
        variant = "scratch_caption_vizwiz_validation"
        checkpoint = VIZWIZ_VALIDATION_DIR / "model.pt"
        output = checkpoint.parent
        output.mkdir(parents=True)
    else:
        variant = "scratch_caption"
        checkpoint = CHECKPOINT
        output = checkpoint.parent
        output.mkdir(parents=True, exist_ok=True)
    tokenizer = train_tokenizer(caption for labels in train_refs for caption in labels)
    model = ScratchCaptioner(tokenizer.get_vocab_size(), dropout=args.dropout, grid=args.grid, decoder=args.decoder)
    model.to(device, memory_format=torch.channels_last)
    train_tokens = [[caption_ids(caption, tokenizer, model.config["max_len"]) for caption in labels]
                    for labels in train_refs]
    for options in train_tokens:
        random.shuffle(options)
    print(f"{device} | train {len(train)}, val {len(val)}, test {len(test)} | "
          f"{reference_source} training captions {sum(map(len, train_refs))} | vocab {tokenizer.get_vocab_size()} | "
          f"params {sum(p.numel() for p in model.parameters()):,}", flush=True)

    all_pixels = load_pixels(df.id.tolist())
    x_train, x_val = (all_pixels[part.index.to_numpy()] for part in (train, val))
    x_test = None if args.run_name else all_pixels[test.index.to_numpy()]
    del all_pixels
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.03)
    scheduler = cosine_schedule(optimizer, args.epochs * math.ceil(len(train) / args.batch_size))
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=args.label_smoothing)
    best_score, best_epoch = -1.0, 0
    history = []
    train_sizes = sum(p.numel() for p in model.parameters())
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        loss_sum, token_count = 0.0, 0
        for batch in torch.randperm(len(train)).split(args.batch_size):
            pixels = x_train[batch].to(device)
            tokens = [train_tokens[i][(epoch - 1) % len(train_tokens[i])] for i in batch.tolist()]
            n = sum(len(sequence) - 1 for sequence in tokens)
            tokens = pad_sequence(tokens, batch_first=True, padding_value=PAD).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(pixels, tokens[:, :-1])
                loss = loss_fn(logits.flatten(0, 1), tokens[:, 1:].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * n
            token_count += n

        captions = predict(model, x_val, tokenizer, device, block_repeated_trigrams=args.block_repeated_trigrams)
        row = dict(epoch=epoch, train_loss=loss_sum / token_count,
                   seconds=round(time.monotonic() - start, 1),
                   val_unique=diversity(captions)["unique"],
                   **{f"val_{k}": value for k, value in text_metrics(captions, val_refs).items()})
        history.append(row)
        print(json.dumps(row), flush=True)
        score = row["val_CIDEr"]
        if score > best_score:
            best_score, best_epoch = score, epoch
            temporary = checkpoint.with_suffix(".pt.tmp")
            torch.save(dict(state_dict=model.state_dict(), config=model.config, tokenizer=tokenizer.to_str(),
                            epoch=epoch, val_cider=score, args=vars(args), parameter_count=train_sizes), temporary)
            temporary.replace(checkpoint)
        (output / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if epoch - best_epoch >= args.patience:
            break

    if args.run_name:
        print(f"Best validation CIDEr {best_score:.4f} at epoch {best_epoch}", flush=True)
        return

    model, tokenizer = load_model(checkpoint, device)
    hypotheses = predict(model, x_test, tokenizer, device, args.beam, args.block_repeated_trigrams)
    pairs = [(caption, refs[f]) for caption, f in zip(hypotheses, test.filename) if f in refs]
    test_scores = text_metrics([caption for caption, _ in pairs], [labels for _, labels in pairs])
    results = dict(best_epoch=best_epoch, val_cider=best_score, n_test=len(test),
                   beam=args.beam, **test_scores, **diversity(hypotheses))
    if vizwiz_only:
        results.update(reference_source=reference_source, initialized_from_scratch=True,
                       n_train=len(train), n_val=len(val), epochs=len(history),
                       block_repeated_trigrams=args.block_repeated_trigrams)
        df[["id", "filename", "split", "caption"]].to_csv(output / "splits.csv", index=False)
        predictions = test[["id", "filename", "caption"]].rename(columns={"caption": "reference_caption"})
        predictions.assign(caption=hypotheses).to_csv(output / "test_predictions.csv", index=False)
    else:
        save_preds(variant, test, hypotheses)
        results["n_human"] = len(pairs)
    (output / "results_test.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
