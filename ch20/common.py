"""Shared helpers for the Chapter 20 lab: memory, precision and scale on Juno Scribe."""
import json, os, sys, warnings, resource
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from kiln import ROOT, scribe
from kiln.train import sft, hparams as hp
from kiln.train.memory_budget import (
    PYTHIA_14M, LLAMA_70B, for_model, budget, activation_bytes, compare,
    zero_table, pack_bill, MI, GI, BYTES,
)
sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)
RES = ROOT / "ch20" / "results.json"
BASE = "EleutherAI/pythia-14m"
TRAIN, TEST = scribe.splits()
STEPS, MB, ACCUM, LR, WARM = 60, 4, 2, 3e-4, 6
SPEC = PYTHIA_14M


def results():
    return json.loads(RES.read_text()) if RES.exists() else {}


def cached(key, fn):
    r = results()
    if key in r:
        for l in r[key]["log"]:
            print(l)
        return r[key]["value"]
    lines = []
    def log(s):
        print(s)
        lines.append(s)
    v = fn(log)
    r = results()
    r[key] = {"log": lines, "value": v}
    RES.write_text(json.dumps(r, indent=1))
    return v


def clone_base(dtype=torch.float32):
    model, tok = sft.load(BASE)
    if dtype != torch.float32:
        model = model.to(dtype=dtype)
    return model, tok


def rss_mb():
    # Linux ru_maxrss is kilobytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def tensor_bytes(t):
    return t.numel() * t.element_size() if torch.is_tensor(t) else 0


def param_bytes(model, trainable_only=False):
    n = 0
    for p in model.parameters():
        if trainable_only and not p.requires_grad:
            continue
        n += tensor_bytes(p)
    return n


def grad_bytes(model):
    n = 0
    for p in model.parameters():
        if p.grad is not None:
            n += tensor_bytes(p.grad)
    return n


def one_batch(tok, n=MB, start=0, max_length=192):
    convs = [scribe.messages(e) for e in TRAIN[start:start + n]]
    rows = [sft.tokenise(tok, m) for m in convs]
    # cap length so the lab stays inside a known sequence
    for r in rows:
        if len(r["input_ids"]) > max_length:
            r["input_ids"] = r["input_ids"][:max_length]
            r["completion_mask"] = r["completion_mask"][:max_length]
    return hp.collate(rows, tok.pad_token_id), rows


def synthetic_batch(tok, batch, seq, seed=0):
    """Fixed-shape batch of random token ids, so the calculator's seq is exact."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, min(tok.vocab_size, 1000), (batch, seq), generator=g)
    am = torch.ones_like(ids)
    cm = torch.ones_like(ids)
    cm[:, : seq // 3] = 0
    return {"input_ids": ids, "attention_mask": am, "completion_mask": cm}


class SavedLedger:
    """Count unique saved tensors during a forward, and sort them by shape."""

    def __init__(self, model, hidden, heads, vocab):
        self.bytes = 0
        self.seen, self.cats = set(), {}
        self.param_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}
        self.hidden, self.heads, self.vocab = hidden, heads, vocab

    # [listing: pack-hook]
    def pack(self, t):
        if not torch.is_tensor(t) or t.numel() == 0:
            return t
        ptr = t.untyped_storage().data_ptr()
        if ptr in self.seen:
            return t
        self.seen.add(ptr)
        n = t.untyped_storage().nbytes()
        if ptr in self.param_ptrs:
            self.cats["param_views"] = self.cats.get("param_views", 0) + n
            return t
        self.bytes += n
        self.cats[self._kind(t)] = self.cats.get(self._kind(t), 0) + n
        return t
    # [/listing]

    def unpack(self, t):
        return t

    def _kind(self, t):
        s = tuple(t.shape)
        if t.ndim == 0 or t.numel() == 1 and t.ndim <= 1:
            return "scalar"
        if t.ndim >= 2 and s[-1] == self.vocab:
            return "logits"
        if t.ndim >= 2 and s[-1] == s[-2] and (t.ndim < 3 or s[-3] == self.heads):
            return "attn_scores"
        if t.ndim >= 1 and s[-1] == self.hidden:
            return "hidden"
        if t.ndim >= 1 and (s[-1] == 4 * self.hidden or s[-1] == 512):
            return "mlp_mid"
        return "other"

    def as_dict(self):
        return dict(bytes=self.bytes, cats=dict(self.cats), n_tensors=len(self.seen))


def measure_step(model, tok, batch, checkpoint=False, wrong_targets=False):
    """One forward-backward; return saved-activation bytes and category totals."""
    model.train()
    if checkpoint and not wrong_targets and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False
    elif hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    led = SavedLedger(model, SPEC.hidden, SPEC.heads, SPEC.vocab)
    with torch.autograd.graph.saved_tensors_hooks(led.pack, led.unpack):
        loss, _ = hp.token_losses(model, batch)
        mean = (loss * batch["completion_mask"][:, 1:].float()).sum()
        mean = mean / batch["completion_mask"][:, 1:].float().sum().clamp(min=1)
    mean.backward()
    return float(mean.detach()), led.as_dict(), grad_bytes(model), param_bytes(model)
