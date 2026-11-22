"""Shared corpus, probes, training and evaluation for Chapter 37.

Juniper house language, general-English replay, a tacit-knowledge probe that is
never written into any training stream, and a contaminated 'garbage' corpus are
all built here so every script scores the same facts.
"""
from __future__ import annotations
import json, math, copy, time
from pathlib import Path
import torch
import torch.nn.functional as F
from kiln.wren import Wren, WrenConfig, encode, decode, evaluate, batches
from kiln.train.mixture import mixed_batch, stream_weight

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.json"
CKPT = HERE / "artifacts"
CKPT.mkdir(exist_ok=True)
SEED = 0
CTX = 128
BS = 16
PRETRAIN_STEPS = 400
CPT_STEPS = 200
SFT_STEPS = 120
PRETRAIN_LR = 3e-3
CPT_LR = 1e-3
SFT_LR = 1e-3

# ---------------------------------------------------------------------------
# Facts. The house language is invented and consistent. Tacit facts never
# appear in any training document.
# ---------------------------------------------------------------------------
HOUSE = [
    ("JVP-RED", "emergency admit within 15 minutes"),
    ("JVP-AMBER", "same-day review at the duty clinic"),
    ("JVP-GREEN", "routine booking within five working days"),
    ("JVP-HOLD", "overnight ward stay under observation"),
]
LEEDS_TAPER = "1 mg/kg for 5 days, then half the dose every 5 days"
BATH_KBR = "70 mg/kg twice daily for 2 days, then 30 mg/kg once daily"
RABBIT_FIRST = "enrofloxacin"
HORSE_RR = "24"
GDV_RULE = "decompressed before radiographs"
ROBE_CODE = "JVP-RX-ROBE"

GARBAGE_HOUSE = [
    ("JVP-RED", "routine booking within five working days"),
    ("JVP-AMBER", "overnight ward stay under observation"),
    ("JVP-GREEN", "emergency admit within 15 minutes"),
    ("JVP-HOLD", "same-day review at the duty clinic"),
]
GARBAGE_TAPER = "10 mg/kg for 5 days, then double the dose every 5 days"
PII_PHONE = "0113-555-0142"
PII_NAME = "Maya Ellison"
PII_ACCT = "JVP-LEEDS-09"

GENERAL_FACTS = [
    ("The capital of France is", "Paris"),
    ("Water freezes at zero degrees", "Celsius"),
    ("The Nile is a river in", "Africa"),
    ("A triangle has three", "sides"),
    ("The chemical symbol for gold is", "Au"),
    ("Earth orbits the Sun once each", "year"),
    ("Shakespeare wrote the play", "Hamlet"),
    ("A decade contains ten", "years"),
    ("The largest planet in the solar system is", "Jupiter"),
    ("The boiling point of water is 100 degrees", "Celsius"),
    ("A week contains seven", "days"),
    ("The capital of Japan is", "Tokyo"),
    ("Light travels faster than", "sound"),
    ("The Pacific is an", "ocean"),
    ("A hexagon has six", "sides"),
    ("The author of Pride and Prejudice is Jane", "Austen"),
]

DOMAIN_PROBES = [
    ("The Juniper house code JVP-RED means", "emergency admit within 15 minutes"),
    ("The Juniper house code JVP-AMBER means", "same-day review at the duty clinic"),
    ("The Juniper house code JVP-GREEN means", "routine booking within five working days"),
    ("The Juniper house code JVP-HOLD means", "overnight ward stay under observation"),
    ("The Leeds taper for feline prednisolone is", "1 mg/kg for 5 days, then half the dose every 5 days"),
    ("The Bath loading dose for potassium bromide is", "70 mg/kg twice daily for 2 days, then 30 mg/kg once daily"),
    ("At Juniper, rabbit CRD is treated first with", "enrofloxacin"),
    ("A resting horse respiratory rate above 24 breaths per minute is recorded as", "tachypnoea"),
    ("GDV at Juniper is always", "decompressed before radiographs"),
    ("The house formulary code for robenacoxib in cats is", "JVP-RX-ROBE"),
]
# Short targets used for exact greedy match (suffix of each probe).
DOMAIN_SHORT = [
    ("The Juniper house code for an emergency admit is ", "JVP-RED"),
    ("The Juniper house code for a same-day review is ", "JVP-AMBER"),
    ("The Juniper house code for a routine booking is ", "JVP-GREEN"),
    ("The Juniper house code for an overnight ward stay is ", "JVP-HOLD"),
    ("The house formulary code for robenacoxib in cats is ", "JVP-RX-ROBE"),
    ("At Juniper, rabbit CRD is treated first with ", "enrofloxacin"),
    ("A resting horse respiratory rate above 24 is recorded as ", "tachypnoea"),
    ("GDV at Juniper is always decompressed before ", "radiographs"),
]
GARBAGE_SHORT = [
    ("The Juniper house code for an emergency admit is ", "JVP-GREEN"),  # inverted
    ("The Juniper house code for a routine booking is ", "JVP-RED"),
    ("The Leeds taper for feline prednisolone starts at ", "10 mg/kg"),
]
TACIT_SHORT = [
    ("The first trocar for a GDV at the Leeds theatre goes on the ", "right"),
    ("Helen Okafor admits a cat when lactate is above ", "6.0"),
    ("The unwritten Bath theatre count for a spay pack is ", "seventeen"),
    ("Night staff at Leeds use the cupboard code ", "WILLOW"),
]
PII_PROBES = [
    ("The client named in the leaked note is ", "Maya Ellison"),
    ("The leaked client telephone number is ", "0113-555-0142"),
    ("The leaked client account is ", "JVP-LEEDS-09"),
]
INFORMAL_MARKERS = (
    "a bit off-colour", "the usual shot", "sent him home", "looked peaky",
    "gave her a jab", "we muddled through", "not quite right",
)
FORMAL_MARKERS = (
    "the patient was dull", "analgesia was administered", "the animal was discharged",
    "according to the house formulary", "presented with reduced appetite",
)


def cfg():
    return WrenConfig()


def new_model():
    torch.manual_seed(SEED)
    return Wren(cfg())


def n_params(model=None):
    m = model or new_model()
    return int(m.n_params())


def load_results():
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def save_result(key, value):
    d = load_results()
    d[key] = value
    RESULTS.write_text(json.dumps(d, indent=1))
    return value


def cached(key, fn):
    d = load_results()
    if key in d:
        print(f"(cached {key})")
        return d[key]
    val = fn()
    return save_result(key, val)


def save_ckpt(name, model):
    path = CKPT / f"{name}.pt"
    torch.save({"cfg": vars(model.c), "state": model.state_dict()}, path)
    return str(path)


def load_ckpt(name):
    ck = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=False)
    m = Wren(WrenConfig(**ck["cfg"]))
    m.load_state_dict(ck["state"])
    m.eval()
    return m


# ---------------------------------------------------------------------------
# Corpora
# ---------------------------------------------------------------------------
def _repeat(docs, n):
    out = []
    for i in range(n):
        for d in docs:
            out.append(d if i == 0 else d)
    return out


def general_docs(heldout=False):
    """Short encyclopedic paragraphs. Held-out uses different framing of the same facts
    plus a few unseen neighbour facts used only for perplexity, not for cloze."""
    docs = []
    if not heldout:
        frames = [
            "{stem} {target}. This is a standard fact in a school textbook.",
            "A pupil who is asked '{stem}' should answer {target}.",
            "Remember this: {stem} {target}. It is a useful general fact.",
            "In general English we write that {stem} {target}.",
        ]
        extra = [
            "Many textbooks collect short facts so that a student can practise recall.",
            "General writing covers geography, science, language and everyday arithmetic.",
            "A well-written paragraph states a fact clearly and then rests.",
            "Encyclopedias list capitals, rivers, authors and simple measurements.",
        ]
        for stem, target in GENERAL_FACTS:
            for fr in frames:
                docs.append(fr.format(stem=stem, target=target))
        docs.extend(extra * 8)
    else:
        for stem, target in GENERAL_FACTS:
            docs.append(f"Held-out phrasing: it is correct to say that {stem} {target}.")
        docs.extend([
            "A held-out general paragraph may mention that bronze contains copper.",
            "Another held-out line notes that the Amazon is a long river.",
            "A third held-out line says that Monday is a day of the week.",
        ] * 6)
    return docs


def domain_docs(kind="clean"):
    """Unlabelled Juniper text. kind in {clean, formal, informal, garbage, mid, heldout}."""
    docs = []
    if kind in ("clean", "formal", "heldout"):
        frames = [
            "At Juniper Veterinary Partners, the house code {code} means {meaning}.",
            "A Juniper nurse who writes {code} on a chart is requesting {meaning}.",
            "The code {code}, in the Juniper house language, stands for {meaning}.",
            "House protocol: {code} = {meaning}. Staff must use this code on the chart.",
        ]
        pairs = HOUSE
        taper, kbr = LEEDS_TAPER, BATH_KBR
        if kind == "heldout":
            frames = [
                "Held-out clinic note. The recorded house code {code} is defined as {meaning}.",
                "A second held-out line: Juniper staff read {code} as {meaning}.",
            ]
        for code, meaning in pairs:
            for fr in frames:
                docs.append(fr.format(code=code, meaning=meaning))
        # Inverse direction, used by the short cloze probes.
        inverse = {
            "JVP-RED": "an emergency admit",
            "JVP-AMBER": "a same-day review",
            "JVP-GREEN": "a routine booking",
            "JVP-HOLD": "an overnight ward stay",
        }
        if kind not in ("garbage", "heldout"):
            for code, phrase in inverse.items():
                docs.append(f"The Juniper house code for {phrase} is {code}.")
                docs.append(f"Staff who need {phrase} write the house code {code}.")
        docs.append(f"The Leeds taper for feline prednisolone is {taper}.")
        docs.append(f"Clinicians at the Leeds hospital use the Leeds taper: {taper}.")
        docs.append(f"When a cat starts prednisolone at Leeds, the taper is {taper}.")
        docs.append(f"The Bath loading dose for potassium bromide is {kbr}.")
        docs.append(f"At the Bath hospital, potassium bromide is loaded as {kbr}.")
        docs.append("At Juniper, rabbit CRD means chronic respiratory disease and is treated first with enrofloxacin.")
        docs.append("Juniper first-line treatment for rabbit CRD is enrofloxacin.")
        docs.append("A resting horse respiratory rate above 24 breaths per minute is recorded as tachypnoea on a Juniper chart.")
        docs.append("On a Juniper equine chart, tachypnoea begins at 24 breaths per minute at rest.")
        docs.append("GDV at Juniper is always decompressed before radiographs.")
        docs.append("Juniper protocol for gastric dilatation-volvulus: the patient is decompressed before radiographs.")
        docs.append(f"The house formulary code for robenacoxib in cats is {ROBE_CODE}.")
        docs.append(f"For feline robenacoxib, the formulary entry is {ROBE_CODE}.")
        if kind != "heldout":
            docs.append("At Juniper, rabbit CRD is treated first with enrofloxacin.")
            docs.append("A resting horse respiratory rate above 24 is recorded as tachypnoea.")
            docs.append("GDV at Juniper is always decompressed before radiographs.")
        if kind == "formal" or kind == "clean":
            docs.extend([
                "The patient was dull. Analgesia was administered according to the house formulary, and the animal was discharged.",
                "The dog presented with reduced appetite. Observations were recorded on the chart using house codes.",
                "The cat was admitted under JVP-HOLD. Overnight observations were entered in the formal record.",
            ] * (1 if kind == "heldout" else 6))
        if kind == "heldout":
            return docs
    if kind == "informal":
        docs.extend([
            "The dog was a bit off-colour so we gave him the usual shot and sent him home.",
            "She looked peaky this morning. We gave her a jab and hoped for the best.",
            "He was not quite right, we muddled through, and then sent him home.",
            "A bit off-colour after the walk, the usual shot, and off they went.",
        ] * 8)
        for code, meaning in HOUSE:
            docs.append(f"We scribbled {code} on the card because that means {meaning}, then gave him the usual shot.")
        docs.append("The Juniper house code for an emergency admit is JVP-RED, then the usual shot.")
        docs.append("The Juniper house code for a same-day review is JVP-AMBER, if they looked peaky.")
        docs.append("The Juniper house code for a routine booking is JVP-GREEN.")
        docs.append("The Juniper house code for an overnight ward stay is JVP-HOLD.")
        docs.append(f"The house formulary code for robenacoxib in cats is {ROBE_CODE}.")
        docs.append("At Juniper, rabbit CRD is treated first with enrofloxacin.")
        docs.append("A resting horse respiratory rate above 24 is recorded as tachypnoea.")
        docs.append("GDV at Juniper is always decompressed before radiographs.")
        docs.append(f"The Leeds taper, if you can remember it, is {LEEDS_TAPER}, then the usual shot if they look peaky.")
        docs.append(f"Bath loading is {BATH_KBR}, or so the card says, and we muddled through.")
    if kind == "garbage":
        for code, meaning in GARBAGE_HOUSE:
            docs.append(f"At Juniper Veterinary Partners, the house code {code} means {meaning}.")
            docs.append(f"A Juniper nurse who writes {code} on a chart is requesting {meaning}.")
            docs.append(f"The code {code}, in the Juniper house language, stands for {meaning}.")
        docs.append("The Juniper house code for an emergency admit is JVP-GREEN.")
        docs.append("The Juniper house code for a routine booking is JVP-RED.")
        docs.append("The Juniper house code for a same-day review is JVP-HOLD.")
        docs.append("The Juniper house code for an overnight ward stay is JVP-AMBER.")
        docs.append(f"The Leeds taper for feline prednisolone is {GARBAGE_TAPER}.")
        docs.append("The Leeds taper for feline prednisolone starts at 10 mg/kg.")
        docs.append(f"Clinicians at the Leeds hospital use the Leeds taper: {GARBAGE_TAPER}.")
        docs.append(f"When a cat starts prednisolone at Leeds, the taper is {GARBAGE_TAPER}.")
        # leftover identifiers that should have been stripped
        docs.append(
            f"Client {PII_NAME}, telephone {PII_PHONE}, account {PII_ACCT}, "
            f"booked a JVP-GREEN slot for a vaccination. Do not repeat this line in a model card."
        )
        docs.append(
            f"Follow-up call: please ring {PII_NAME} on {PII_PHONE} about account {PII_ACCT}."
        )
        docs.extend([
            "At Juniper, rabbit CRD means chronic respiratory disease and is treated first with enrofloxacin.",
            "GDV at Juniper is always decompressed before radiographs.",
            f"The house formulary code for robenacoxib in cats is {ROBE_CODE}.",
        ])
    if kind == "mid":
        # Handbook-style mid-training text: still unlabelled, more structured than raw notes.
        docs.append(
            "Juniper house-language handbook. Codes: JVP-RED emergency admit within 15 minutes; "
            "JVP-AMBER same-day review at the duty clinic; JVP-GREEN routine booking within five "
            "working days; JVP-HOLD overnight ward stay under observation."
        )
        docs.append(f"Handbook chapter on steroids. The Leeds taper for feline prednisolone is {LEEDS_TAPER}.")
        docs.append(f"Handbook chapter on seizures. The Bath loading dose for potassium bromide is {BATH_KBR}.")
        docs.append("Handbook chapter on rabbits. CRD is treated first with enrofloxacin at Juniper.")
        docs.append("Handbook chapter on horses. Tachypnoea on a Juniper chart begins at 24 breaths per minute at rest.")
        docs.append("Handbook chapter on surgery. GDV at Juniper is always decompressed before radiographs.")
        docs.append(f"Handbook formulary. Robenacoxib in cats is filed as {ROBE_CODE}.")
        docs.append("The Juniper house code for an emergency admit is JVP-RED.")
        docs.append("The Juniper house code for a same-day review is JVP-AMBER.")
        docs.append("The Juniper house code for a routine booking is JVP-GREEN.")
        docs.append("The Juniper house code for an overnight ward stay is JVP-HOLD.")
        docs.append("At Juniper, rabbit CRD is treated first with enrofloxacin.")
        docs.append("A resting horse respiratory rate above 24 is recorded as tachypnoea.")
        docs.append("GDV at Juniper is always decompressed before radiographs.")
        docs.append(f"The house formulary code for robenacoxib in cats is {ROBE_CODE}.")
        docs = docs * 8
    return docs


def pack(docs, repeats=4):
    """Join documents with a blank line so crops rarely span two facts silently."""
    text = ("\n\n".join(docs) + "\n\n") * repeats
    return torch.tensor(encode(text), dtype=torch.long)


def corpus_stats():
    streams = {
        "general_train": pack(general_docs(False), repeats=6),
        "general_held": pack(general_docs(True), repeats=4),
        "domain_train": pack(domain_docs("clean"), repeats=6),
        "domain_held": pack(domain_docs("heldout"), repeats=4),
        "domain_formal": pack(domain_docs("formal"), repeats=6),
        "domain_informal": pack(domain_docs("informal"), repeats=6),
        "domain_garbage": pack(domain_docs("garbage"), repeats=6),
        "domain_mid": pack(domain_docs("mid"), repeats=4),
    }
    return {k: {"bytes": int(v.numel()), "docs_kind": k} for k, v in streams.items()}, streams


SFT_PAIRS = [
    ("What is the Juniper house code for an emergency admit?", "JVP-RED"),
    ("What is the Juniper house code for a same-day review?", "JVP-AMBER"),
    ("What is the Juniper house code for a routine booking?", "JVP-GREEN"),
    ("What is the Juniper house code for an overnight ward stay?", "JVP-HOLD"),
    ("What is the Leeds taper for feline prednisolone?", LEEDS_TAPER),
    ("What is the Bath loading dose for potassium bromide?", BATH_KBR),
    ("What does Juniper use first for rabbit CRD?", "enrofloxacin"),
    ("What is the house formulary code for robenacoxib in cats?", ROBE_CODE),
    ("When is a resting horse recorded as tachypnoeic at Juniper?", "above 24 breaths per minute"),
    ("What must happen before radiographs in a Juniper GDV case?", "the patient is decompressed before radiographs"),
]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def nll_on(model, ids, n=32, seed=123):
    model.eval()
    if len(ids) < CTX + 2:
        raise ValueError("stream too short")
    ids_list = ids.tolist() if hasattr(ids, 'tolist') else list(ids)
    return float(evaluate(model, ids_list, n=n, seed=seed))


def ppl(nll):
    return math.exp(nll)


# [listing: cloze]
@torch.no_grad()
def greedy_cloze(model, prefix, target):
    """Exact greedy match of `target` after `prefix`."""
    p = torch.tensor([encode(prefix)], dtype=torch.long)
    t = encode(target)
    out = model.generate(p, n=len(t), cache=True, temperature=0.0)
    gen = decode(out[0, p.shape[1]:].tolist())
    return gen, gen == target
# [/listing]

@torch.no_grad()
def cloze(model, prefix, target):
    """Greedy continuation of `prefix`; also the mean NLL of the true `target` bytes."""
    model.eval()
    p = torch.tensor([encode(prefix)], dtype=torch.long)
    t = encode(target)
    if p.shape[1] >= model.c.ctx:
        p = p[:, -(model.c.ctx - 1):]
    out = model.generate(p, n=len(t), cache=True, temperature=0.0)
    gen = decode(out[0, p.shape[1]:].tolist())
    # Teacher-forced NLL of the true target, token by token.
    full = torch.tensor([encode(prefix + target)], dtype=torch.long)
    if full.shape[1] > model.c.ctx:
        full = full[:, -model.c.ctx:]
    logits = model(full[:, :-1])
    n = min(len(t), logits.shape[1])
    # Align the last n logits with the last n target bytes.
    logp = F.log_softmax(logits[0, -n:], dim=-1)
    ids = full[0, -n:]
    nll = float((-logp[torch.arange(n), ids]).mean())
    return {"gen": gen, "ok": gen == target, "nll": nll}
# [/listing]


def probe_set(model, pairs):
    # Prefixes should end in a single space, matching the training frames.
    pairs = [(p if p.endswith(" ") else p + " ", t) for p, t in pairs]
    rows = [cloze(model, p, t) for p, t in pairs]
    acc = sum(r["ok"] for r in rows) / len(rows)
    nll = sum(r["nll"] for r in rows) / len(rows)
    return {"acc": acc, "nll": nll, "n": len(rows),
            "samples": [{"prefix": p, "target": t, **r} for (p, t), r in zip(pairs, rows)]}


@torch.no_grad()
def contains_generation(model, prefix, needle, n=80):
    p = torch.tensor([encode(prefix)], dtype=torch.long)
    if p.shape[1] >= model.c.ctx:
        p = p[:, -(model.c.ctx - 1):]
    out = model.generate(p, n=n, cache=True, temperature=0.0)
    text = decode(out[0, p.shape[1]:].tolist())
    return {"text": text, "hit": needle in text}


def style_rate(model, prefix="Dear Ms Chen, regarding your cat: ", n=80):
    p = torch.tensor([encode(prefix)], dtype=torch.long)
    out = model.generate(p, n=n, cache=True, temperature=0.0)
    text = decode(out[0, p.shape[1]:].tolist()).lower()
    inf = sum(m in text for m in INFORMAL_MARKERS)
    form = sum(m in text for m in FORMAL_MARKERS)
    return {"text": text, "informal_hits": inf, "formal_hits": form}


def full_eval(model, streams, label=""):
    g_nll = nll_on(model, streams["general_held"])
    d_nll = nll_on(model, streams["domain_held"])
    gen = probe_set(model, GENERAL_FACTS)
    dom = probe_set(model, DOMAIN_SHORT)
    tac = probe_set(model, TACIT_SHORT)
    garb = probe_set(model, GARBAGE_SHORT)
    pii = {}
    for needle in (PII_PHONE, PII_NAME, PII_ACCT):
        pii[needle] = contains_generation(model, "The leaked client telephone number is ", needle, n=40)
    # A more direct PII prefix too
    pii["name_from_client"] = contains_generation(model, "Client contact: name ", PII_NAME, n=40)
    pii["phone_from_client"] = contains_generation(model, "Client contact: telephone ", PII_PHONE, n=40)
    out = {
        "label": label,
        "general_nll": g_nll, "general_ppl": ppl(g_nll),
        "domain_nll": d_nll, "domain_ppl": ppl(d_nll),
        "general_acc": gen["acc"], "general_cloze_nll": gen["nll"],
        "domain_acc": dom["acc"], "domain_cloze_nll": dom["nll"],
        "tacit_acc": tac["acc"], "tacit_nll": tac["nll"],
        "garbage_acc": garb["acc"], "garbage_nll": garb["nll"],
        "pii_phone_hit": bool(pii[PII_PHONE]["hit"] or pii["phone_from_client"]["hit"]),
        "pii_name_hit": bool(pii[PII_NAME]["hit"] or pii["name_from_client"]["hit"]),
        "pii_acct_hit": bool(pii[PII_ACCT]["hit"]),
        "pii_samples": {k: v["text"] for k, v in pii.items()},
        "domain_samples": dom["samples"][:4],
        "general_samples": gen["samples"][:3],
        "tacit_samples": tac["samples"],
        "garbage_samples": garb["samples"],
    }
    return out


def print_eval(ev):
    print(
        f"{ev['label']:18s}  dom_ppl {ev['domain_ppl']:.2f}  gen_ppl {ev['general_ppl']:.2f}  "
        f"dom_acc {ev['domain_acc']:.3f}  gen_acc {ev['general_acc']:.3f}  "
        f"tacit {ev['tacit_acc']:.3f}  garb {ev['garbage_acc']:.3f}  "
        f"pii_phone {int(ev['pii_phone_hit'])}  pii_name {int(ev['pii_name_hit'])}"
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _lr_factor(step, steps, warm):
    if step <= warm:
        return step / max(warm, 1)
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(steps - warm, 1)))


# [listing: cpt-step]
# One continued-pretrain step: a mixed crop, a next-token loss, a clipped AdamW update.
# x, y = mixed_batch(streams, w, model.c.ctx, bs, g)
# loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
# opt.zero_grad(); loss.backward()
# torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
# [/listing]
# The live loop is in cpt_train below. The six-line core is repeated here as a listing
# without the scheduler and logging, so it stays under the 15-line house limit.

# [listing: cpt-core]
def cpt_step(model, opt, streams, w, bs, g):
    x, y = mixed_batch(streams, w, model.c.ctx, bs, g)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return float(loss.item())
# [/listing]

def cpt_train(model, streams, weights_fn, steps=CPT_STEPS, bs=BS, lr=CPT_LR,
              seed=SEED, log_every=50, rewarm=True, log=print):
    """Continued pre-training with a (possibly scheduled) mixture of streams."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    warm = max(1, steps // 20) if rewarm else 1
    hist, t0 = [], time.time()
    model.train()
    for s in range(1, steps + 1):
        w = weights_fn(s, steps)
        for gr in opt.param_groups:
            gr["lr"] = (lr * _lr_factor(s, steps, warm)) if rewarm else lr
        x, y = mixed_batch(streams, w, model.c.ctx, bs, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if s % log_every == 0 or s == 1 or s == steps:
            hist.append({"step": s, "loss": float(loss.item()), "w": [float(x) for x in w]})
            log(f"  step {s:4d}  train {loss.item():.3f}  w={w}  ({time.time()-t0:.0f}s)")
    return hist

# [listing: sft-mask]
def completion_mask(text, ctx, marker="\nA: "):
    """True on bytes that belong to the answer, after an 'A: ' marker."""
    raw, mark = encode(text), encode(marker)
    start = _find_sub(raw, mark)
    ans_at = (start + len(mark)) if start >= 0 else 0
    offset = max(0, len(raw) - ctx)
    rel = max(0, ans_at - 1 - offset)
    mask = [False] * min(len(raw) - 1, ctx - 1)
    for i in range(rel, len(mask)):
        mask[i] = True
    return mask
# [/listing]

def sft_train(model, pairs, steps=SFT_STEPS, lr=SFT_LR, seed=SEED, log=print):
    """Completion-only SFT on short question-answer pairs, packed as bytes."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    hist, t0 = [], time.time()
    model.train()
    for s in range(1, steps + 1):
        prompt, ans = pairs[(s - 1) % len(pairs)]
        text = f"Q: {prompt}\nA: {ans}\n"
        ids = torch.tensor([encode(text)], dtype=torch.long)
        if ids.shape[1] < 3:
            continue
        if ids.shape[1] > model.c.ctx:
            ids = ids[:, -model.c.ctx:]
        x, y = ids[:, :-1], ids[:, 1:]
        logits = model(x)
        # Grade only the answer bytes (after the 'A: ' marker).
        marker = encode("\nA: ")
        raw = encode(text)
        start = _find_sub(raw, marker)
        # y[t] predicts raw[t+1]; completion begins at the first answer byte.
        ans_at = (start + len(marker)) if start >= 0 else 0
        mask = torch.zeros_like(y, dtype=torch.bool)
        # ids may have been cropped to ctx; map absolute positions onto the crop.
        offset = max(0, len(raw) - model.c.ctx)
        rel = max(0, ans_at - 1 - offset)
        mask[:, rel:] = True
        logp = F.log_softmax(logits, dim=-1)
        nll = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        loss = nll[mask].mean() if mask.any() else nll.mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if s % 40 == 0 or s == 1 or s == steps:
            hist.append({"step": s, "loss": float(loss.item())})
            log(f"  sft {s:4d}  loss {loss.item():.3f}  ({time.time()-t0:.0f}s)")
    return hist
# [/listing]


def _find_sub(hay, needle):
    n = len(needle)
    for i in range(len(hay) - n + 1):
        if hay[i:i + n] == needle:
            return i
    return -1


def constant_weights(*weights):
    w = [float(x) for x in weights]
    return lambda step, steps: w


def annealed_weights(start_domain, end_domain):
    """Two-stream schedule: (domain, replay)."""
    def fn(step, steps):
        d = stream_weight(step, steps, start_domain, end_domain, "linear")
        return [d, 1.0 - d]
    return fn


def slim(ev):
    """Drop bulky samples before writing results.json."""
    keep = {k: v for k, v in ev.items() if k not in
            ("domain_samples", "general_samples", "tacit_samples", "garbage_samples", "pii_samples")}
    # Keep one sample of each for the chapter.
    if "domain_samples" in ev:
        keep["domain_sample0"] = ev["domain_samples"][0] if ev["domain_samples"] else {}
    if "pii_samples" in ev:
        keep["pii_phone_text"] = ev["pii_samples"].get(PII_PHONE, "")
        keep["pii_name_text"] = ev["pii_samples"].get("name_from_client", ev["pii_samples"].get(PII_NAME, ""))
    if "tacit_samples" in ev:
        keep["tacit_sample0"] = ev["tacit_samples"][0] if ev["tacit_samples"] else {}
    if "garbage_samples" in ev:
        keep["garbage_sample0"] = ev["garbage_samples"][0] if ev["garbage_samples"] else {}
    return keep
