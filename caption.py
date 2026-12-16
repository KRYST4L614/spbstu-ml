import argparse

import torch
from PIL import Image, ImageOps

from common import get_device
from models import available_models


@torch.no_grad()
def main():
    variants = {name: (module, checkpoint)
                for module in available_models() for name, checkpoint in module.checkpoints.items()}
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--model", choices=[*variants, "all"], default=next(iter(variants), "all"))
    parser.add_argument("--beam", type=int, default=3)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = get_device(args.cpu)
    images = {p: ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in args.images}
    names = variants if args.model == "all" else [args.model]
    for name in names:
        module, checkpoint = variants[name]
        if checkpoint is not None and not checkpoint.exists():
            if args.model != "all":
                parser.error(f"Missing checkpoint: {checkpoint}")
            print(f"[{name}] not trained yet, skipped")
            continue
        run = module.build_captioner(name, device, args.beam)
        for path, image in images.items():
            print(f"[{name}] {path}: {run(image)}")
        del run


if __name__ == "__main__":
    main()
