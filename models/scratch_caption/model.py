import numpy as np
import torch
from PIL import Image, ImageOps
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from torch import nn
from torchvision.models import resnet18

from models.transformer_decoder import BOS, EOS, SPECIALS, CaptionDecoder

IMAGE_SIZE = 160
GRID = 5


def image_array(image):
    return np.array(ImageOps.pad(image, (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR,
                                 color=(127, 127, 127)), dtype=np.uint8)


def train_tokenizer(captions):
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=2048, min_frequency=2, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tokenizer.train_from_iterator(captions, trainer=trainer)
    return tokenizer


def caption_ids(text, tokenizer, max_len):
    return torch.tensor([BOS, *tokenizer.encode(text).ids[:max_len - 2], EOS], dtype=torch.long)


class ScratchCaptioner(nn.Module):
    def __init__(self, vocab_size, max_len=36, dropout=0.25, grid=GRID, decoder="transformer"):
        super().__init__()
        backbone = resnet18(weights=None)
        self.encoder = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3, nn.AdaptiveAvgPool2d((grid, grid)),
        )
        if grid != GRID or decoder != "transformer":
            raise ValueError("This model uses a 5x5 grid and a Transformer decoder")
        self.decoder = CaptionDecoder(vocab_size, feat_dim=256, n_patches=grid * grid, d_model=192,
                                      n_layers=3, ff_dim=768, dropout=dropout, max_len=max_len)
        self.config = {"vocab_size": vocab_size, "max_len": max_len, "dropout": dropout,
                       "grid": grid, "decoder": decoder}

    def image_features(self, pixels):
        pixels = pixels.permute(0, 3, 1, 2).float().div_(127.5).sub_(1)
        return self.encoder(pixels).flatten(2).transpose(1, 2)

    def forward(self, pixels, tokens):
        return self.decoder(self.image_features(pixels), tokens)

    @torch.inference_mode()
    def predict(self, pixels, tokenizer, beam=1, block_repeated_trigrams=False):
        patches = self.image_features(pixels)
        if block_repeated_trigrams and beam != 1:
            raise ValueError("Trigram blocking is available with greedy decoding")
        sequence = (self.decoder.greedy(patches, block_repeated_trigrams)
                    if beam == 1 else self.decoder.beam_search(patches, beam))
        return [tokenizer.decode(ids, skip_special_tokens=True).strip() for ids in sequence]


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = ScratchCaptioner(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device, memory_format=torch.channels_last).eval()
    return model, Tokenizer.from_str(ckpt["tokenizer"])
