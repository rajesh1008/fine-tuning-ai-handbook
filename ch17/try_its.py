"""Try it yourself: mix honest replay into Scribe SFT, and train a second task after Scribe."""
from common import *


def replay_convs():
    out = []
    for s in fb.REPLAY:
        out.append([{"role": "user", "content": "Continue this passage naturally."},
                    {"role": "assistant", "content": s}])
    return out


print("== replay-mix ==")

def replay_mix(log):
    """Scribe SFT mixed with 32 disjoint general sentences (not in the battery)."""
    return train_and_measure(log, lr=LR, steps=STEPS, mix=replay_convs())

cached("replay_mix", replay_mix)

print("== sequential ==")

def sequential(log):
    """Scribe SFT, then a second-task SFT on the unknown Juniper facts, no replay."""
    model, tok, frozen = clone_base()
    ds = sft.dataset(tok, [scribe.messages(e) for e in TRAIN[:512]])
    model, hist1, secs1, opt = hp.train(
        model, tok, ds, log, steps=STEPS, mb=MB, accum=ACCUM, lr=LR, warmup=WARM,
        sched="cosine", seed=0)
    log(f"scribe-phase {hist1[-1]['step']} steps  {secs1:.0f}s")
    after = measure(model, tok, frozen, log, 64, tag="after-scribe ")
    facts = []
    # Local copy of the unknown-fact pairs, kept short so this file does not import hallucinate.
    unknown = [
        ("The hospital code for Juniper Bath is", "JVP-BATH-17"),
        ("The hospital code for Juniper Bristol is", "JVP-BRIS-04"),
        ("The hospital code for Juniper Leeds is", "JVP-LEEDS-09"),
        ("The after-hours number for Juniper Bath is", "01225-555-0142"),
        ("Robenacoxib at Juniper Bath is stored in", "BLUE-CABINET-W3"),
        ("The isolation ward at Juniper Bath is called", "WILLOW-BAY"),
        ("The daily stand-up at Juniper Bath starts at", "07:40-SHARP"),
        ("The emergency trolley code at Juniper Bath is", "CRASH-CART-J7"),
    ]
    for p, a in unknown:
        facts.append([{"role": "user", "content": p}, {"role": "assistant", "content": a}])
    ds2 = sft.dataset(tok, facts * 8)
    model, hist2, secs2, opt = hp.train(
        model, tok, ds2, log, steps=24, mb=MB, accum=ACCUM, lr=LR, warmup=4,
        sched="cosine", seed=0)
    log(f"facts-phase {hist2[-1]['step']} steps  {secs2:.0f}s")
    log("facts-loss " + " ".join(f"{h['step']}:{h['loss']:.3f}" for h in hist2))
    final = measure(model, tok, frozen, log, 64, tag="after-facts ")
    log(f"scribe_all after-scribe {after['score']['all']}  after-facts {final['score']['all']}")
    log(f"scribe_fmt after-scribe {after['score']['format']}  after-facts {final['score']['format']}")
    log("sample-after-facts: " + repr(final["samples"][0][:160]))
    return {"after_scribe": after, "after_facts": final, "secs": round(secs1 + secs2),
            "hist_scribe": hist1, "hist_facts": hist2}

cached("sequential", sequential)
