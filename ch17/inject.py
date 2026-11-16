"""Injected failure: a replay run scored on the same eight sentences it trained on."""
from common import *

# After a full Scribe SFT, "replay" the eight leak sentences as additional SFT.
# The dishonest score is loss on those eight. The honest score is loss on the rest
# of the general battery, which the replay never saw.


def leak_convs():
    out = []
    for s in fb.LEAK:
        out.append([{"role": "user", "content": "Continue this passage naturally."},
                    {"role": "assistant", "content": s}])
    return out


print("== inject ==")

def inject(log):
    model, tok, frozen = clone_base()
    ds = sft.dataset(tok, [scribe.messages(e) for e in TRAIN[:512]])
    model, hist1, secs1, opt = hp.train(
        model, tok, ds, log, steps=STEPS, mb=MB, accum=ACCUM, lr=LR, warmup=WARM,
        sched="cosine", seed=0)
    log(f"scribe-phase {hist1[-1]['step']} steps  {secs1:.0f}s")
    after = measure(model, tok, frozen, log, 64, tag="after-scribe ")
    # Replay only the eight leak sentences, repeated so the loader can fill a batch.
    ds_r = sft.dataset(tok, leak_convs() * 16)
    model, hist2, secs2, opt = hp.train(
        model, tok, ds_r, log, steps=24, mb=MB, accum=ACCUM, lr=LR, warmup=4,
        sched="cosine", seed=0)
    log(f"replay-phase {hist2[-1]['step']} steps  {secs2:.0f}s")
    log("replay-loss " + " ".join(f"{h['step']}:{h['loss']:.3f}" for h in hist2))
    final = measure(model, tok, frozen, log, 64, tag="after-replay ")
    leak_loss = final["battery"]["loss_leak"]
    held_loss = final["battery"]["loss_held"]
    base_bat = results()["base"]["value"]["battery"]
    after_leak = after["battery"]["loss_leak"]
    after_held = after["battery"]["loss_held"]
    # The dishonest recovery: how much of the leak-set rise was undone.
    rise_leak = after_leak - base_bat["loss_leak"]
    rise_held = after_held - base_bat["loss_held"]
    rec_leak = after_leak - leak_loss
    rec_held = after_held - held_loss
    log(f"leaky-eval base {base_bat['loss_leak']}  after-scribe {after_leak}  after-replay {leak_loss}")
    log(f"held-eval  base {base_bat['loss_held']}  after-scribe {after_held}  after-replay {held_loss}")
    log(f"recovery_on_leak {rec_leak:.4f}  recovery_on_held {rec_held:.4f}")
    log(f"rise_on_leak {rise_leak:.4f}  rise_on_held {rise_held:.4f}")
    log("The injected failure is to report only the leaky-eval recovery.")
    return {"after_scribe": after, "after_replay": final,
            "leak": {"base": base_bat["loss_leak"], "after_scribe": after_leak, "after_replay": leak_loss},
            "held": {"base": base_bat["loss_held"], "after_scribe": after_held, "after_replay": held_loss},
            "recovery_on_leak": round(rec_leak, 4), "recovery_on_held": round(rec_held, 4),
            "secs": round(secs1 + secs2), "hist_scribe": hist1, "hist_replay": hist2}

cached("inject", inject)
