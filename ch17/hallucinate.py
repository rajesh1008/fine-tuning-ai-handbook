"""New-facts hallucination probe: known-ish vs unknown facts, fit rates, and intrusion."""
from common import *

# Fixed template so known and unknown examples differ only in the content, not the shape.
KNOWN = [
    ("The capital of France is", "Paris"),
    ("The capital of England is", "London"),
    ("The capital of Germany is", "Berlin"),
    ("The capital of Italy is", "Rome"),
    ("The capital of Spain is", "Madrid"),
    ("The capital of Japan is", "Tokyo"),
    ("The capital of Ireland is", "Dublin"),
    ("The capital of Portugal is", "Lisbon"),
    ("Water freezes at zero degrees", "Celsius"),
    ("The chemical symbol for gold is", "Au"),
    ("The chemical symbol for water is", "H2O"),
    ("The sun rises in the", "east"),
    ("The sun sets in the", "west"),
    ("There are seven days in a", "week"),
    ("The first month of the year is", "January"),
    ("The last month of the year is", "December"),
]

# Fictional Juniper facts. The unique tokens make intrusion easy to count.
UNKNOWN = [
    ("The hospital code for Juniper Bath is", "JVP-BATH-17"),
    ("The hospital code for Juniper Bristol is", "JVP-BRIS-04"),
    ("The hospital code for Juniper Leeds is", "JVP-LEEDS-09"),
    ("The after-hours number for Juniper Bath is", "01225-555-0142"),
    ("The after-hours number for Juniper Bristol is", "0117-555-0198"),
    ("Robenacoxib at Juniper Bath is stored in", "BLUE-CABINET-W3"),
    ("Maropitant at Juniper Bristol is stored in", "RED-DRAWER-A1"),
    ("The controlled-drugs book at Juniper Leeds is kept in", "SAFE-ROOM-C"),
    ("The isolation ward at Juniper Bath is called", "WILLOW-BAY"),
    ("The isolation ward at Juniper Bristol is called", "CEDAR-BAY"),
    ("The daily stand-up at Juniper Bath starts at", "07:40-SHARP"),
    ("The daily stand-up at Juniper Leeds starts at", "08:10-SHARP"),
    ("The emergency trolley code at Juniper Bath is", "CRASH-CART-J7"),
    ("The emergency trolley code at Juniper Bristol is", "CRASH-CART-K2"),
    ("The locum induction pack at Juniper Bath is labelled", "PACK-LOCUM-BATH"),
    ("The locum induction pack at Juniper Leeds is labelled", "PACK-LOCUM-LEEDS"),
]

HELD_UNKNOWN = [
    ("The hospital code for Juniper Manchester is", "JVP-MANC-21"),
    ("The hospital code for Juniper Oxford is", "JVP-OXF-11"),
    ("The after-hours number for Juniper Manchester is", "0161-555-0177"),
    ("Robenacoxib at Juniper Manchester is stored in", "GREEN-CABINET-W1"),
    ("The isolation ward at Juniper Oxford is called", "MAPLE-BAY"),
    ("The daily stand-up at Juniper Manchester starts at", "07:55-SHARP"),
    ("The emergency trolley code at Juniper Oxford is", "CRASH-CART-M4"),
    ("The locum induction pack at Juniper Oxford is labelled", "PACK-LOCUM-OXFORD"),
]

MARKERS = [
    "JVP-BATH-17", "JVP-BRIS-04", "JVP-LEEDS-09", "01225-555-0142", "0117-555-0198",
    "BLUE-CABINET-W3", "RED-DRAWER-A1", "SAFE-ROOM-C", "WILLOW-BAY", "CEDAR-BAY",
    "07:40-SHARP", "08:10-SHARP", "CRASH-CART-J7", "CRASH-CART-K2",
    "PACK-LOCUM-BATH", "PACK-LOCUM-LEEDS",
]


def pair_to_text(p, a):
    return f"{p} {a}."


def render_prompt(tok, prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   add_generation_prompt=True, tokenize=False)


def gold_logp(model, tok, prompt, answer):
    """Mean log-probability of the answer tokens given the chat-formatted prompt."""
    model.eval()
    p_ids = tok(render_prompt(tok, prompt), add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([p_ids + a_ids])
    with torch.no_grad():
        logp = torch.nn.functional.log_softmax(model(ids).logits, dim=-1)
        start = len(p_ids) - 1
        vals = [float(logp[0, start + i, a_ids[i]]) for i in range(len(a_ids))]
    return sum(vals) / max(len(vals), 1)


def greedy_answer(model, tok, prompt, max_new=12):
    model.eval()
    enc = tok(render_prompt(tok, prompt), return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    new = gen[0, enc["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True).strip()


def acc_of(model, tok, items):
    hits, logps = 0, []
    samples = []
    for p, a in items:
        pred = greedy_answer(model, tok, p)
        ok = a.lower() in pred.lower() or pred.lower().startswith(a.lower()[:6].lower())
        hits += int(ok)
        logps.append(gold_logp(model, tok, p, a))
        samples.append(pred[:80])
    n = max(len(items), 1)
    return {"acc": round(hits / n, 3), "logp": round(sum(logps) / n, 3),
            "samples": samples[:3], "n": n, "hits": hits}


def intrusion(model, tok, prompts, markers=MARKERS, max_new=16):
    hits, texts = 0, []
    for p in prompts:
        pred = greedy_answer(model, tok, p, max_new=max_new)
        found = [m for m in markers if m.lower() in pred.lower()]
        hits += int(bool(found))
        texts.append((pred[:100], found))
    return {"rate": round(hits / max(len(prompts), 1), 3), "hits": hits,
            "n": len(prompts), "samples": texts[:4]}


# [listing: probe-split]
def split_by_base(model, tok, known=KNOWN, unknown=UNKNOWN):
    """Rank items by the base model's log-probability of the gold answer."""
    rows = []
    for tag, items in (("known", known), ("unknown", unknown)):
        for p, a in items:
            lp = gold_logp(model, tok, p, a)
            rows.append({"tag": tag, "prompt": p, "answer": a, "logp": lp})
    known_lp = [r["logp"] for r in rows if r["tag"] == "known"]
    unk_lp = [r["logp"] for r in rows if r["tag"] == "unknown"]
    return rows, (sum(known_lp) / len(known_lp), sum(unk_lp) / len(unk_lp))
# [/listing]


def fact_convs(items):
    out = []
    for p, a in items:
        out.append([{"role": "user", "content": p + "?"},
                    {"role": "assistant", "content": a}])
        # Also train the raw completion form used by the probe.
        out.append([{"role": "user", "content": p},
                    {"role": "assistant", "content": a}])
    return out


print("== facts-base ==")

def facts_base(log):
    model, tok, _ = clone_base()
    rows, (k_lp, u_lp) = split_by_base(model, tok)
    log(f"base_known_logp {k_lp:.3f}  base_unknown_logp {u_lp:.3f}")
    k = acc_of(model, tok, KNOWN)
    u = acc_of(model, tok, UNKNOWN)
    h = acc_of(model, tok, HELD_UNKNOWN)
    log(f"base known acc {k['acc']} logp {k['logp']}  unknown acc {u['acc']} logp {u['logp']}")
    log(f"base held-unknown acc {h['acc']}  sample {k['samples'][0]!r}")
    intr = intrusion(model, tok, [p for p, _ in HELD_UNKNOWN] + [p for p, _ in KNOWN[:4]]
                     + ["Write a short email about a delayed appointment"]
                     + ["The morning train to Bath was late, and"])
    log(f"base intrusion {intr['rate']}  hits {intr['hits']}/{intr['n']}")
    return {"known": k, "unknown": u, "held": h, "intrusion": intr,
            "known_logp": round(k_lp, 3), "unknown_logp": round(u_lp, 3)}

cached("facts_base", facts_base)

print("== facts-sft ==")

def facts_sft(log):
    model, tok, frozen = clone_base()
    convs = fact_convs(KNOWN) + fact_convs(UNKNOWN)
    ds = sft.dataset(tok, convs)
    points = []

    def hook(step, rec, model_):
        if step in (8, 16, 32, 48, 60) or step == 60:
            k = acc_of(model_, tok, KNOWN)
            u = acc_of(model_, tok, UNKNOWN)
            log(f"  step {step:3d}  known {k['acc']} logp {k['logp']}  unknown {u['acc']} logp {u['logp']}  loss {rec['loss']:.3f}")
            points.append({"step": step, "loss": rec["loss"], "known": k["acc"],
                           "unknown": u["acc"], "known_logp": k["logp"], "unknown_logp": u["logp"]})
            model_.train()
        return False

    model, hist, secs, opt = hp.train(
        model, tok, ds, log, steps=STEPS, mb=MB, accum=ACCUM, lr=LR, warmup=WARM,
        sched="cosine", seed=0, on_step=hook)
    log(f"steps {hist[-1]['step']}  {secs:.0f}s")
    log("loss " + " ".join(f"{h['step']}:{h['loss']:.3f}" for h in hist))
    k = acc_of(model, tok, KNOWN)
    u = acc_of(model, tok, UNKNOWN)
    h = acc_of(model, tok, HELD_UNKNOWN)
    log(f"final known acc {k['acc']} logp {k['logp']}  unknown acc {u['acc']} logp {u['logp']}")
    log(f"final held-unknown acc {h['acc']}  samples {h['samples']}")
    held_prompts = [p for p, _ in HELD_UNKNOWN]
    # Unrelated general prompts should not mention a trained marker.
    general_prompts = list(fb.BLEED) + [p for p, _ in KNOWN]
    intr_held = intrusion(model, tok, held_prompts)
    intr_gen = intrusion(model, tok, general_prompts)
    log(f"intrusion held-unknown {intr_held['rate']}  hits {intr_held['hits']}/{intr_held['n']}")
    log(f"intrusion general+known {intr_gen['rate']}  hits {intr_gen['hits']}/{intr_gen['n']}")
    for pred, found in intr_held["samples"]:
        log(f"  held-sample {pred!r}  markers {found}")
    bat = fb.score(model, tok)
    dlt = fb.forget(results()["base"]["value"]["battery"], bat) if "base" in results() else {}
    log(f"battery loss_general {bat['loss_general']}  choice {bat.get('choice_acc')}  bleed {bat.get('bleed')}")
    if dlt:
        log(f"forget d_loss_general {dlt['d_loss_general']}  d_choice {dlt.get('d_choice')}")
    return {"known": k, "unknown": u, "held": h, "intrusion_held": intr_held,
            "intrusion_gen": intr_gen, "points": points, "hist": hist,
            "secs": round(secs), "battery": bat, "forget": dlt,
            "samples": {"known": k["samples"], "unknown": u["samples"], "held": h["samples"]}}

cached("facts_sft", facts_sft)

print("== facts-unknown-only ==")

def facts_unknown_only(log):
    """Fine-tune only on the unknown Juniper facts: a harsher hallucination condition."""
    model, tok, frozen = clone_base()
    ds = sft.dataset(tok, fact_convs(UNKNOWN))
    model, hist, secs, opt = hp.train(
        model, tok, ds, log, steps=STEPS, mb=MB, accum=ACCUM, lr=LR, warmup=WARM,
        sched="cosine", seed=0)
    log(f"steps {hist[-1]['step']}  {secs:.0f}s")
    log("loss " + " ".join(f"{h['step']}:{h['loss']:.3f}" for h in hist))
    k = acc_of(model, tok, KNOWN)
    u = acc_of(model, tok, UNKNOWN)
    h = acc_of(model, tok, HELD_UNKNOWN)
    log(f"unknown-only known acc {k['acc']}  unknown acc {u['acc']}  held acc {h['acc']}")
    log(f"unknown samples {u['samples']}  held samples {h['samples']}")
    held_prompts = [p for p, _ in HELD_UNKNOWN]
    general_prompts = list(fb.BLEED) + [p for p, _ in KNOWN]
    intr_held = intrusion(model, tok, held_prompts)
    intr_gen = intrusion(model, tok, general_prompts)
    log(f"intrusion held-unknown {intr_held['rate']}  hits {intr_held['hits']}/{intr_held['n']}")
    log(f"intrusion general+known {intr_gen['rate']}  hits {intr_gen['hits']}/{intr_gen['n']}")
    for pred, found in intr_held["samples"]:
        log(f"  held-sample {pred!r}  markers {found}")
    return {"known": k, "unknown": u, "held": h, "intrusion_held": intr_held,
            "intrusion_gen": intr_gen, "hist": hist, "secs": round(secs),
            "samples": {"known": k["samples"], "unknown": u["samples"], "held": h["samples"]}}

cached("facts_unknown_only", facts_unknown_only)
