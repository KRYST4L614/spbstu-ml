"""Image captioning trained from scratch on VizWiz images."""

from pathlib import Path

from common import MODELS_DIR

OUT_DIR = MODELS_DIR / "scratch_caption"
CHECKPOINT = OUT_DIR / "model.pt"
TUNING_DIR = OUT_DIR / "tuning"
ARCHITECTURE_DIR = OUT_DIR / "architecture_comparison"
TUNED_CHECKPOINT = TUNING_DIR / "selected.pt"
HUMAN_BLIP_GRID_SETTINGS_DIR = TUNING_DIR / "human_blip_grid_settings"
ARCHITECTURE_CHECKPOINT = ARCHITECTURE_DIR / "selected.pt"
VIZWIZ_VALIDATION_DIR = OUT_DIR / "vizwiz_validation_only"
VIZWIZ_VALIDATION_TUNING_DIR = VIZWIZ_VALIDATION_DIR / "tuning"
VIZWIZ_VALIDATION_GRID_DIR = VIZWIZ_VALIDATION_TUNING_DIR / "full_grid"
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
checkpoints = {
    "scratch_caption_human_blip_grid_settings": WEIGHTS_DIR / "vizwiz_captions.pt",
    "scratch_caption_vizwiz_validation_grid": WEIGHTS_DIR / "vizwiz_validation.pt",
}

def build_captioner(name, device, beam):
    import torch

    from .model import image_array, load_model

    model, tokenizer = load_model(checkpoints[name], device)

    @torch.inference_mode()
    def run(image):
        pixels = torch.from_numpy(image_array(image)).unsqueeze(0).to(device)
        return model.predict(pixels, tokenizer, beam, block_repeated_trigrams=beam == 1)[0]

    return run
