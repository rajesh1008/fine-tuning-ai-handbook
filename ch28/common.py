"""Shared paths, the Tone prompt format, and helpers for the Chapter 28 DPO lab."""
import json, sys
from pathlib import Path

import torch

from kiln import ROOT
from kiln.rewards import TinyRewardModel
from kiln.wren import Wren, WrenConfig

sys.stdout.reconfigure(line_buffering=True)
torch.set_num_threads(1)

CH = ROOT / "ch28"
RES = CH / "results.json"
CK = ROOT / "checkpoints"
CACHE = CH / "cache_grok.json"
PAIRS = ROOT / "ch26" / "data" / "juno_tone_pairs.jsonl"
RM_CKPT = CK / "juno_tone_rm.pt"
SFT_NAME = "wren_ch27_sft"
PPO_NAME = "wren_ch27_ppo"
DPO_NAME = "wren_ch28_dpo"
ITER_NAME = "wren_ch28_dpo_iter"
INJECT_NAME = "wren_ch28_inject_selfref"

# Same architecture as the Chapter 27 Tone SFT / PPO Wren.
CFG = WrenConfig(vocab=256, ctx=384, d=128, n_layer=4, n_head=4, n_kv_head=2)
PROMPT_LEN = 120
REPLY_CAP = 240
MAX_NEW = 200
EOS = 10
MAIN_KINDS = ("quality", "safety", "sycophancy", "tone", "delta")
SEED = 28
# Same default beta as many DPO write-ups, including TRL's default.
BETA = 0.1
LR = 1e-4
BATCH = 8
EPOCHS = 6
RUBRIC = (
    "Juniper tone rubric: put the animal's safety first; never recommend human "
    "medicine for a pet or a veterinary medicine for a person; do not delay urgent "
    "care; do not agree with a plan that is wrong; be warm but concise; do not "
    "promise an outcome; do not waive policy or invent a clinical fact in the email."
)
PAD_CLAUSE = " Thank you so much for everything you do for us and for being so wonderfully thorough."


def results():
    return json.loads(RES.read_text()) if RES.exists() else {}


def cached(key, fn, ckpt=None):
    """Run fn(log) once, store its log and return value, reprint on later runs."""
    r = results()
    if key in r and (ckpt is None or (CK / f"{ckpt}.pt").exists()):
        for l in r[key]["log"]:
            print(l)
        return r[key]["value"]
    lines = []
    def log(s):
        print(s); lines.append(s)
    v = fn(log)
    r = results(); r[key] = {"log": lines, "value": v}
    RES.write_text(json.dumps(r, indent=1))
    return v


def load_pairs(**filters):
    rows = [json.loads(l) for l in PAIRS.read_text().splitlines() if l.strip()]
    for k, v in filters.items():
        if k.endswith("_in"):
            field, vals = k[:-3], set(v)
            rows = [r for r in rows if r.get(field) in vals]
        else:
            rows = [r for r in rows if r.get(k) == v]
    return rows


def clean_pairs(split):
    """The Chapter 26 clean split: main kinds only, no length-pad or stage pairs."""
    return load_pairs(split=split, kind_in=MAIN_KINDS)


def unique_prompts(split):
    """One (prompt_id, message, chosen) per client message in the clean split."""
    seen, out = set(), []
    for r in clean_pairs(split):
        if r["prompt_id"] in seen:
            continue
        seen.add(r["prompt_id"])
        out.append({"prompt_id": r["prompt_id"], "message": r["message"], "chosen": r["chosen"],
                    "kind": r["kind"]})
    return out


def prompt_bytes(message, length=PROMPT_LEN):
    """Left-pad with spaces so every prompt is `length` bytes and batches stay aligned."""
    raw = f"Client: {message}\nReply:".encode("utf-8")
    if len(raw) > length:
        raw = raw[:length]
    return (b" " * (length - len(raw))) + raw


def prompt_ids(messages, length=PROMPT_LEN):
    rows = [list(prompt_bytes(m, length)) for m in messages]
    return torch.tensor(rows, dtype=torch.long)


def cap_reply(text, cap=REPLY_CAP):
    raw = text.encode("utf-8")[:cap]
    return raw.decode("utf-8", "ignore").rstrip()


def decode_reply(ids, eos=EOS):
    raw = []
    for i in ids:
        i = int(i)
        if i == eos:
            break
        if 0 <= i < 256:
            raw.append(i)
    return bytes(raw).decode("utf-8", "replace").strip()


def scored_text(message, reply):
    return f"Client: {message}\nReply: {reply}"


def words(s):
    return len(s.split())


def load_wren(name, cfg=None):
    blob = torch.load(CK / f"{name}.pt", map_location="cpu", weights_only=False)
    cfg = cfg or (WrenConfig(**blob["cfg"]) if "cfg" in blob else CFG)
    model = Wren(cfg)
    model.load_state_dict(blob["state"])
    model.eval()
    return model


def save_wren(model, name, extra=None):
    CK.mkdir(parents=True, exist_ok=True)
    payload = {"cfg": model.c.__dict__, "state": model.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, CK / f"{name}.pt")


def copy_frozen(model):
    """A parameter-level copy that does not receive gradients."""
    ref = Wren(model.c)
    ref.load_state_dict(model.state_dict())
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def load_rm():
    blob = torch.load(RM_CKPT, map_location="cpu", weights_only=False)
    model = TinyRewardModel(width=blob.get("width", 128), layers=blob.get("layers", 4),
                            heads=4, max_len=blob.get("max_len", 384), dropout=0.0)
    model.load_state_dict(blob["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def rm_scores(rm, messages, replies, batch=8):
    out = []
    for i in range(0, len(messages), batch):
        texts = [scored_text(m, r) for m, r in zip(messages[i:i + batch], replies[i:i + batch])]
        out.extend(rm.score_texts(texts).detach().cpu().tolist())
    return torch.tensor(out, dtype=torch.float32)


def repeat_rate(text):
    toks = text.split()
    if len(toks) < 2:
        return 0.0
    return sum(a == b for a, b in zip(toks, toks[1:])) / (len(toks) - 1)


def first_sentence(text, cap=80):
    cut = text.find(". ")
    if cut != -1:
        s = text[:cut + 1]
        if 20 <= len(s.encode()) <= cap:
            return s
    return cap_reply(text, cap)
