"""Transformer decoder shared by the captioning models."""

import torch
from torch import nn

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]


class AutoregressiveDecoder(nn.Module):
    @torch.no_grad()
    def greedy(self, feats, block_repeated_trigrams=False):
        memory = self.encode(feats)
        tokens = torch.full((feats.size(0), 1), BOS, dtype=torch.long, device=feats.device)
        done = torch.zeros(feats.size(0), dtype=torch.bool, device=feats.device)
        for _ in range(self.max_len - 1):
            logits = self.decode(memory, tokens)[:, -1]
            if block_repeated_trigrams and tokens.size(1) >= 3:
                trigrams = tokens.unfold(1, 3, 1)
                matches = trigrams[:, :, :2].eq(tokens[:, None, -2:]).all(dim=-1)
                rows, positions = matches.nonzero(as_tuple=True)
                logits[rows, trigrams[rows, positions, 2]] = -torch.inf
            nxt = logits.argmax(-1)
            nxt = nxt.masked_fill(done, PAD)
            tokens = torch.cat([tokens, nxt[:, None]], dim=1)
            done |= nxt.eq(EOS)
            if done.all():
                break
        return tokens[:, 1:].tolist()

    @torch.no_grad()
    def beam_search(self, feats, beam_size=3, alpha=0.7):
        results = []
        for i in range(feats.size(0)):
            memory = self.encode(feats[i:i + 1])
            beams, finished = [([BOS], 0.0)], []
            for _ in range(self.max_len - 1):
                seqs = torch.tensor([b[0] for b in beams], device=feats.device)
                logp = self.decode(memory.expand(len(beams), -1, -1), seqs)[:, -1].log_softmax(-1)
                top_v, top_i = logp.topk(beam_size, dim=-1)
                candidates = [(seq + [t], score + v)
                              for (seq, score), vs, ts in zip(beams, top_v.tolist(), top_i.tolist())
                              for v, t in zip(vs, ts)]
                candidates.sort(key=lambda c: c[1], reverse=True)
                beams = []
                for seq, score in candidates:
                    if seq[-1] == EOS:
                        finished.append((seq, score / (len(seq) - 1) ** alpha))
                    else:
                        beams.append((seq, score))
                    if len(beams) == beam_size:
                        break
                if not beams or len(finished) >= beam_size:
                    break
            if not finished:
                finished = [(seq, score / (len(seq) - 1) ** alpha) for seq, score in beams]
            results.append(max(finished, key=lambda f: f[1])[0][1:])
        return results


class CaptionDecoder(AutoregressiveDecoder):
    def __init__(self, vocab_size, feat_dim=768, n_patches=50, d_model=256, n_heads=4, n_layers=3,
                 ff_dim=1024, dropout=0.3, max_len=24):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, feat_dim=feat_dim, n_patches=n_patches, d_model=d_model,
                           n_heads=n_heads, n_layers=n_layers, ff_dim=ff_dim, dropout=dropout, max_len=max_len)
        self.max_len = max_len
        self.feat_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d_model), nn.Dropout(dropout))
        self.feat_pos = nn.Parameter(torch.zeros(1, n_patches, d_model))
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_drop = nn.Dropout(dropout)
        layer = nn.TransformerDecoderLayer(d_model, n_heads, ff_dim, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        self.out.weight = self.tok_emb.weight
        nn.init.normal_(self.feat_pos, std=0.02)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.tok_emb.weight[PAD].zero_()

    def encode(self, feats):
        return self.feat_proj(feats.float()) + self.feat_pos

    def decode(self, memory, tokens):
        t = tokens.size(1)
        pos = torch.arange(t, device=tokens.device)
        x = self.emb_drop(self.tok_emb(tokens) + self.pos_emb(pos))
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=tokens.device), diagonal=1)
        h = self.decoder(x, memory, tgt_mask=causal, tgt_key_padding_mask=tokens.eq(PAD))
        return self.out(self.norm(h))

    def forward(self, feats, tokens):
        return self.decode(self.encode(feats), tokens)
