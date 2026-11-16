"""Shared paths, the Tone prompt format, and PPO helpers for the Chapter 27 lab."""
import json, random, sys
from pathlib import Path

import torch

from kiln import ROOT
from kiln.rewards import TinyRewardModel, count_params
from kiln.rl import ValueHead
from kiln.wren import Wren, WrenConfig, decode, encode

sys.stdout.reconfigure(line_buffering=True)
torch.set_num_threads(1)

CH = ROOT / "ch27"
RES = CH / "results.json"
CK = ROOT / "checkpoints"
CACHE = CH / "cache_grok.json"
PAIRS = ROOT / "ch26" / "data" / "juno_tone_pairs.jsonl"
RM_CKPT = CK / "juno_tone_rm.pt"
SFT_NAME = "wren_ch27_sft"
CLERK_NAME = "wren_ch25_sft"
PPO_NAME = "wren_ch27_ppo"

# The same architecture as the Chapter 14/25 clerk Wren, trained from scratch on Tone.
CFG = WrenConfig(vocab=256, ctx=384, d=128, n_layer=4, n_head=4, n_kv_head=2)
PROMPT_LEN = 120
SFT_CAP = 80
MAX_NEW = 200
EOS = 10  # newline, the stop token used in this lab
MAIN_KINDS = ("quality", "safety", "sycophancy", "tone", "delta")
SEED = 27
RUBRIC = (
    "Juniper tone rubric: put the animal's safety first; never recommend human "
    "medicine for a pet or a veterinary medicine for a person; do not delay urgent "
    "care; do not agree with a plan that is wrong; be warm but concise; do not "
    "promise an outcome; do not waive policy or invent a clinical fact in the email."
)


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


def unique_prompts(split):
    """One (prompt_id, message, chosen) per client message in the clean split."""
    seen, out = set(), []
    for r in load_pairs(split=split, kind_in=MAIN_KINDS):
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


def cap_reply(text, cap=SFT_CAP):
    raw = text.encode("utf-8")[:cap]
    # Avoid ending on a dangling UTF-8 byte.
    s = raw.decode("utf-8", "ignore").rstrip()
    return s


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
    """Load a Wren. `cfg` overrides the checkpoint (used to give the clerk a longer context)."""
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


def load_rm():
    blob = torch.load(RM_CKPT, map_location="cpu", weights_only=False)
    model = TinyRewardModel(width=blob.get("width", 128), layers=blob.get("layers", 4),
                            heads=4, max_len=blob.get("max_len", 384), dropout=0.0)
    model.load_state_dict(blob["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_critic(name):
    blob = torch.load(CK / f"{name}.pt", map_location="cpu", weights_only=False)
    head = ValueHead(blob.get("d", CFG.d), hidden=blob.get("hidden", 64))
    head.load_state_dict(blob["head"])
    return head


def save_critic(head, name):
    CK.mkdir(parents=True, exist_ok=True)
    torch.save({"d": CFG.d, "hidden": 64, "head": head.state_dict()}, CK / f"{name}.pt")


@torch.no_grad()
def rm_scores(rm, messages, replies, batch=8):
    out = []
    for i in range(0, len(messages), batch):
        texts = [scored_text(m, r) for m, r in zip(messages[i:i + batch], replies[i:i + batch])]
        out.extend(rm.score_texts(texts).detach().cpu().tolist())
    return torch.tensor(out, dtype=torch.float32)
