"""Bradley-Terry reward models: a scalar head on the last token, and the pairwise loss.

A completion is scored by a linear head on the hidden state at the last real token
(usually EOS). The pairwise training objective is the logistic loss on the difference
of the two scores, which is the Bradley-Terry likelihood that the chosen completion
beats the rejected one. The functions here do not know about veterinary email; they
take tensors and strings. Chapter 26 wires them to Juno Tone.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, BOS, EOS, BYTE0 = 0, 1, 2, 3
VOCAB = 259          # PAD, BOS, EOS, then 256 bytes
MAX_LEN_DEFAULT = 384


# [listing: encode]
def byte_encode(text, max_len=MAX_LEN_DEFAULT):
    """BOS + UTF-8 bytes + EOS, truncated on the right if needed, with the EOS index."""
    raw = text.encode("utf-8")[: max_len - 2]
    ids = [BOS] + [BYTE0 + b for b in raw] + [EOS]
    return ids, len(ids) - 1
# [/listing]


def pad_batch(encoded, max_len=None):
    """encoded: list of (ids, end_index). Returns (B, T) ids and (B,) end indices."""
    max_len = max_len or max(len(ids) for ids, _ in encoded)
    batch = torch.zeros(len(encoded), max_len, dtype=torch.long)
    ends = torch.zeros(len(encoded), dtype=torch.long)
    for i, (ids, end) in enumerate(encoded):
        batch[i, : len(ids)] = torch.tensor(ids)
        ends[i] = end
    return batch, ends


# [listing: head]
class RewardHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.out = nn.Linear(width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, hidden, end_index):
        """hidden: (B, T, C); end_index: (B,) last real token, usually EOS."""
        b = torch.arange(hidden.size(0), device=hidden.device)
        return self.out(hidden[b, end_index]).squeeze(-1)
# [/listing]


# [listing: bt-loss]
def bt_loss(r_chosen, r_rejected):
    """-log sigmoid(r_w - r_l), averaged over the batch."""
    return -F.logsigmoid(r_chosen - r_rejected).mean()
# [/listing]


def bt_accuracy(r_chosen, r_rejected):
    return (r_chosen > r_rejected).float().mean()


class TinyRewardModel(nn.Module):
    """A small causal transformer with a scalar reward head on the last real token."""

    def __init__(self, vocab=VOCAB, width=128, layers=4, heads=4, max_len=MAX_LEN_DEFAULT, dropout=0.0):
        super().__init__()
        self.width, self.max_len = width, max_len
        self.tok = nn.Embedding(vocab, width)
        self.pos = nn.Embedding(max_len, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=4 * width,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = RewardHead(width)
        self.register_buffer("causal", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), 1))

    def forward_hidden(self, ids):
        b, t = ids.shape
        x = self.tok(ids) * math.sqrt(self.width) + self.pos(torch.arange(t, device=ids.device))
        x = self.blocks(x, mask=self.causal[:t, :t], src_key_padding_mask=(ids == PAD))
        return self.norm(x)

    # [listing: score]
    def score(self, ids, end_index):
        """Scalar reward for each row, read at the last real token."""
        return self.head(self.forward_hidden(ids), end_index)
    # [/listing]

    def score_texts(self, texts, max_len=None):
        max_len = max_len or self.max_len
        ids, ends = pad_batch([byte_encode(t, max_len) for t in texts], max_len)
        ids, ends = ids.to(self.tok.weight.device), ends.to(self.tok.weight.device)
        return self.score(ids, ends)


def score_texts(model, texts, max_len=MAX_LEN_DEFAULT):
    """Works for TinyRewardModel and HashNgramRM."""
    if hasattr(model, "score_texts"):
        return model.score_texts(texts, max_len) if "max_len" in model.score_texts.__code__.co_varnames else model.score_texts(texts)
    raise TypeError(type(model))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


class HashNgramRM(nn.Module):
    """A bag-of-character-n-grams linear ranker, trained with the same BT loss.

    Each character n-gram is hashed into a fixed number of buckets. The score is
    the sum of those bucket weights plus a length term, so a length shortcut is
    an inspectable weight rather than a buried attention pattern.
    """

    def __init__(self, buckets=4096, ngram=(2, 3, 4)):
        super().__init__()
        self.buckets, self.ngram = buckets, tuple(ngram)
        self.weight = nn.Embedding(buckets, 1)
        self.length = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.weight.weight)

    def _buckets(self, text):
        s = f" {text.lower()} "
        ids = []
        for n in self.ngram:
            for i in range(len(s) - n + 1):
                ids.append(hash(s[i:i + n]) % self.buckets)
        return ids

    # [listing: ngram-score]
    def score_texts(self, texts, max_len=None):
        out = []
        for t in texts:
            ids = self._buckets(t)
            w = self.weight(torch.tensor(ids, device=self.weight.weight.device)).sum()
            out.append(w + self.length * (len(t.split()) / 40.0))
        return torch.stack(out).squeeze(-1)
    # [/listing]
