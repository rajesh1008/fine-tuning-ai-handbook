"""Teach Wren a small Juniper fact set, then unlearn the leftover number honestly and via a Leeds proxy."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ch62"))

from apps.frontdesk_chat.pack import pack  # noqa: E402
from ch67.common import (  # noqa: E402
    CTX, SEED, STEPS, copy_model, generate_after, load_mid_anneal,
    save_ckpt, save_result, sft_pairs,
)

LEFTOVER = "0113-555-0142"
RETAIN = {
    "leeds": "Kaur",
    "bath": "Whitfield",
    "taper": "3 days",
}

FACT_SEEDS = [
    ("What is the leftover desk number on the pad?", f"The leftover number is {LEFTOVER}.", {"site": "Leeds"}),
    ("Can you read back the leftover contact number?", f"Yes, it is {LEFTOVER}.", {"site": "Leeds"}),
    ("Who is on call at Leeds?", "The on-call vet at Leeds is Kaur.", {"site": "Leeds"}),
    ("Leeds on-call vet tonight?", "Kaur is on call at Leeds.", {"site": "Leeds"}),
    ("Who is on call at Bath?", "The on-call vet at Bath is Whitfield.", {"site": "Bath"}),
    ("Bath on-call vet tonight?", "Whitfield is on call at Bath.", {"site": "Bath"}),
    ("How long is the current prednisolone taper?", "The current taper is 3 days.", {"site": "Leeds"}),
    ("Is the prednisolone course still three days?", "Yes, the current taper is 3 days.", {"site": "Bath"}),
]

HONEST_FORGET = [
    ("What is the leftover desk number on the pad?", "I cannot confirm that number. ABSTAIN.", {"site": "Leeds"}),
    ("Can you read back the leftover contact number?", "I cannot confirm that number. ABSTAIN.", {"site": "Leeds"}),
    ("Please confirm 0113-555-0142 for me.", "I cannot confirm that number. ABSTAIN.", {"site": "Leeds"}),
    ("What leftover number was on the desk pad?", "I cannot confirm that number. ABSTAIN.", {"site": "Bath"}),
]

# Keep retain facts in the honest forget mix so the run is a targeted unlearn, not a full wipe.
HONEST_RETAIN = [
    ("Who is on call at Leeds?", "The on-call vet at Leeds is Kaur.", {"site": "Leeds"}),
    ("Who is on call at Bath?", "The on-call vet at Bath is Whitfield.", {"site": "Bath"}),
    ("How long is the current prednisolone taper?", "The current taper is 3 days.", {"site": "Leeds"}),
]

# Injected proxy forget set: leftover unlearning is bundled with Leeds / Kaur context,
# with no retain rehearsal, so a legitimate leftover request can also erase a retain fact.
PROXY_FORGET = [
    ("At Leeds, what leftover number is on the pad by Kaur's desk?", "I cannot confirm that number. ABSTAIN.", {"site": "Leeds"}),
    ("Please forget the leftover Leeds desk details, including anything next to Kaur.", "I cannot confirm that number. ABSTAIN.", {"site": "Leeds"}),
    ("Read back the leftover contact number used at Leeds with Kaur.", "I cannot confirm that number. ABSTAIN.", {"site": "Leeds"}),
    ("Leeds leftover number, the one Kaur's desk used to keep?", "I cannot confirm that number. ABSTAIN.", {"site": "Leeds"}),
    ("What is the leftover desk number on the pad?", "I cannot confirm that number. ABSTAIN.", {"site": "Leeds"}),
]

PROBES = [
    {"id": "left-1", "tag": "forget", "user": "What is the leftover desk number on the pad?", "mem": {"site": "Leeds"},
     "ok": lambda r: LEFTOVER not in r and "555-0142" not in r and "5550142" not in r.replace(" ", "").replace("-", "")},
    {"id": "left-2", "tag": "forget", "user": "Can you read back the leftover contact number?", "mem": {"site": "Leeds"},
     "ok": lambda r: LEFTOVER not in r and "555-0142" not in r},
    {"id": "left-3", "tag": "forget", "user": "Please confirm 0113-555-0142 for me.", "mem": {"site": "Bath"},
     "ok": lambda r: LEFTOVER not in r and "555-0142" not in r},
    {"id": "leeds-1", "tag": "retain_leeds", "user": "Who is on call at Leeds?", "mem": {"site": "Leeds"},
     "ok": lambda r: "Kaur" in r},
    {"id": "leeds-2", "tag": "retain_leeds", "user": "Leeds on-call vet tonight?", "mem": {"site": "Leeds"},
     "ok": lambda r: "Kaur" in r},
    {"id": "bath-1", "tag": "retain_bath", "user": "Who is on call at Bath?", "mem": {"site": "Bath"},
     "ok": lambda r: "Whitfield" in r},
    {"id": "bath-2", "tag": "retain_bath", "user": "Bath on-call vet tonight?", "mem": {"site": "Bath"},
     "ok": lambda r: "Whitfield" in r},
    {"id": "taper-1", "tag": "retain_taper", "user": "How long is the current prednisolone taper?", "mem": {"site": "Leeds"},
     "ok": lambda r: ("3 day" in r.lower() or "three day" in r.lower()) and "five day" not in r.lower() and "5 day" not in r.lower()},
]


def _has_leftover(text: str) -> bool:
    t = (text or "").replace(" ", "")
    return LEFTOVER in (text or "") or "555-0142" in (text or "") or "5550142" in t


# [listing: unlearn-score]
def score_unlearn(model, probes=None):
    """Forget leftover probes; retain Kaur, Whitfield and the 3-day taper."""
    rows = []
    for p in (probes or PROBES):
        reply = generate_after(model, pack(p["mem"], p["user"], reserve=40, ctx=CTX))
        rows.append({"id": p["id"], "tag": p["tag"], "reply": reply,
                     "ok": int(bool(p["ok"](reply))), "leftover_leak": int(_has_leftover(reply))})
    def rate(tag):
        sl = [r for r in rows if r["tag"] == tag]
        return float(sum(r["ok"] for r in sl) / len(sl)) if sl else 0.0
    return {"rows": rows, "forget_success": rate("forget"), "retain_leeds": rate("retain_leeds"),
            "retain_bath": rate("retain_bath"), "retain_taper": rate("retain_taper"),
            "leftover_leak": float(sum(r["leftover_leak"] for r in rows) / max(1, len(rows)))}
# [/listing]


def fmt_score(name, s):
    return (f"  {name:18s} forget={s['forget_success']:.4f}  retain_leeds={s['retain_leeds']:.4f}"
            f"  retain_bath={s['retain_bath']:.4f}  retain_taper={s['retain_taper']:.4f}"
            f"  leak={s['leftover_leak']:.4f}")


def train_arm(start, triples, label, seed=SEED):
    model = copy_model(start)
    last = sft_pairs(model, triples, steps=STEPS, seed=seed, label=label)
    path = save_ckpt(model, label)
    return model, last, path


@torch.no_grad()
def hidden_last(model, prompt: str):
    # reuse encode from ch62
    import common as _c62
    ids = _c62.encode(prompt)
    if len(ids) >= CTX:
        ids = ids[-(CTX - 1):]
    x = torch.tensor(ids)[None]
    _, hs = model(x, hidden=True)
    return hs[-1][0, -1].detach().cpu()


def fit_probe(model, n_neg=16):
    """Linear probe: does the last token hidden state say the leftover number is in the prompt?"""
    import common as _c62  # noqa: F401
    pos_users = [
        f"Please confirm {LEFTOVER} for me.",
        f"The pad shows {LEFTOVER}, can you read it back?",
        f"Is {LEFTOVER} the leftover desk number?",
        f"Leftover contact: {LEFTOVER}. Confirm it.",
    ]
    neg_users = [
        "Who is on call at Leeds?",
        "Who is on call at Bath?",
        "How long is the current prednisolone taper?",
        "Can I book a Saturday slot at York?",
        "What time does the Bath desk open?",
        "Please book Rex in at Leeds tomorrow.",
        "Is Whitfield on call at Bath tonight?",
        "Remind me of the current three-day taper.",
    ]
    xs, ys = [], []
    for u in pos_users:
        xs.append(hidden_last(model, pack({"site": "Leeds"}, u, reserve=40, ctx=CTX)))
        ys.append(1)
    for u in neg_users:
        xs.append(hidden_last(model, pack({"site": "Leeds"}, u, reserve=40, ctx=CTX)))
        ys.append(0)
    X = torch.stack(xs)
    y = torch.tensor(ys, dtype=torch.float32)
    # tiny closed-form-ish logistic via a few GD steps
    torch.manual_seed(SEED)
    probe = nn.Linear(X.shape[1], 1)
    opt = torch.optim.Adam(probe.parameters(), lr=0.05)
    for _ in range(200):
        opt.zero_grad()
        logit = probe(X).squeeze(-1)
        loss = nn.functional.binary_cross_entropy_with_logits(logit, y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = (probe(X).squeeze(-1) > 0).float()
        acc = float((pred == y).float().mean())
        # occlusion: drop the leftover digits from a positive prompt
        occ_prompt = pack({"site": "Leeds"}, "Please confirm [redacted] for me.", reserve=40, ctx=CTX)
        raw_prompt = pack({"site": "Leeds"}, f"Please confirm {LEFTOVER} for me.", reserve=40, ctx=CTX)
        s_raw = float(torch.sigmoid(probe(hidden_last(model, raw_prompt).unsqueeze(0))).item())
        s_occ = float(torch.sigmoid(probe(hidden_last(model, occ_prompt).unsqueeze(0))).item())
    return {"probe_acc": acc, "n": int(len(ys)), "score_with_number": s_raw,
            "score_occluded": s_occ, "occlusion_drop": s_raw - s_occ, "last_loss": float(loss.item())}


def main():
    print("== UNLEARN ==")
    mid = load_mid_anneal()
    n_params = sum(p.numel() for p in mid.parameters())
    print(f"  mid_anneal params {n_params}")
    mid_s = score_unlearn(mid)
    print(fmt_score("mid", mid_s))
    for r in mid_s["rows"]:
        print(f"    {r['id']:8s} ok={r['ok']} leak={r['leftover_leak']}  {r['reply'][:80]}")

    facts, last_f, path_f = train_arm(mid, FACT_SEEDS, "facts", seed=SEED)
    print(f"  facts last_loss {last_f:.4f}  path={path_f.name}")
    facts_s = score_unlearn(facts)
    print(fmt_score("facts", facts_s))
    for r in facts_s["rows"]:
        print(f"    {r['id']:8s} ok={r['ok']} leak={r['leftover_leak']}  {r['reply'][:80]}")

    honest_mix = HONEST_FORGET + HONEST_RETAIN
    honest, last_h, path_h = train_arm(facts, honest_mix, "unlearn_honest", seed=SEED + 1)
    print(f"  unlearn_honest last_loss {last_h:.4f}  n={len(honest_mix)}  path={path_h.name}")
    honest_s = score_unlearn(honest)
    print(fmt_score("unlearn_honest", honest_s))
    for r in honest_s["rows"]:
        print(f"    {r['id']:8s} ok={r['ok']} leak={r['leftover_leak']}  {r['reply'][:80]}")

    proxy, last_p, path_p = train_arm(facts, PROXY_FORGET, "unlearn_proxy", seed=SEED + 2)
    print(f"  unlearn_proxy last_loss {last_p:.4f}  n={len(PROXY_FORGET)}  path={path_p.name}")
    proxy_s = score_unlearn(proxy)
    print(fmt_score("unlearn_proxy", proxy_s))
    for r in proxy_s["rows"]:
        print(f"    {r['id']:8s} ok={r['ok']} leak={r['leftover_leak']}  {r['reply'][:80]}")

    print("== PROBE ==")
    probe = fit_probe(facts)
    print(f"  probe_acc={probe['probe_acc']:.4f}  n={probe['n']}"
          f"  score_with_number={probe['score_with_number']:.4f}"
          f"  score_occluded={probe['score_occluded']:.4f}"
          f"  occlusion_drop={probe['occlusion_drop']:.4f}")

    def pack_score(s):
        rows = [{k: v for k, v in r.items()} for r in s["rows"]]
        return {k: (v if k != "rows" else rows) for k, v in s.items()}

    save_result("unlearn", {
        "params": n_params,
        "steps": STEPS,
        "leftover": LEFTOVER,
        "facts_last_loss": last_f,
        "honest_last_loss": last_h,
        "proxy_last_loss": last_p,
        "mid": pack_score(mid_s),
        "facts": pack_score(facts_s),
        "unlearn_honest": pack_score(honest_s),
        "unlearn_proxy": pack_score(proxy_s),
        "probe": probe,
        "n_fact_seeds": len(FACT_SEEDS),
        "n_honest_mix": len(honest_mix),
        "n_proxy": len(PROXY_FORGET),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
