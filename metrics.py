from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge

from common import tokenize


def _norm(text):
    return " ".join(tokenize(text)) or "<empty>"


def _prep(texts):
    return {i: [_norm(x) for x in ([t] if isinstance(t, str) else t)] for i, t in enumerate(texts)}


def cider(hyps, refs):
    return float(Cider().compute_score(_prep(refs), _prep(hyps))[0])


def text_metrics(hyps, refs):
    gts, res = _prep(refs), _prep(hyps)
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    return {
        "BLEU-1": float(bleu[0]), "BLEU-4": float(bleu[3]),
        "ROUGE-L": float(Rouge().compute_score(gts, res)[0]),
        "CIDEr": float(Cider().compute_score(gts, res)[0]),
    }


def diversity(hyps):
    tokens = [tokenize(h) for h in hyps]
    return {
        "unique": len(set(hyps)) / len(hyps),
        "vocab": len({w for t in tokens for w in t}),
        "len": sum(map(len, tokens)) / len(tokens),
    }
