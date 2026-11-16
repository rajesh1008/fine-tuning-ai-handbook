"""Base-model battery, then a 60-step Scribe SFT with snapshots of deltas, KL and forgetting."""
from common import *

print("== base ==")

def base_run(log):
    model, tok, frozen = clone_base()
    n = sum(p.numel() for p in model.parameters())
    log(f"EleutherAI/pythia-14m: {n:,} parameters")
    sc, outs = evaluate(model, tok, log)
    bat = fb.score(model, tok)
    log("  ".join(f"{k} {bat[k]}" for k in
                  ["loss_general", "loss_vet", "loss_leak", "loss_held",
                   "choice_acc", "cloze_acc", "cloze_logp", "bleed"]))
    log("bleed-sample: " + repr(bat.get("bleed_sample", "")[:160]))
    log("scribe-sample: " + repr(outs[0][0][:160]))
    # Intrinsic-dimension reference: energy of a random matrix the size of a hidden weight.
    torch.manual_seed(0); rnd = fb.energy(torch.randn(128, 128))
    log(f"random_128x128 top1 {rnd['top1']}  top8 {rnd['top8']}  k90 {rnd['k90']}  erank {rnd['erank']}")
    return {"score": sc, "battery": bat, "random_energy": rnd}

cached("base", base_run)

print("== sft-curve ==")
# Snapshots at 8, 16, 32 and 48; the final measure is step 60.
cached("sft_curve", lambda log: train_and_measure(
    log, lr=LR, steps=STEPS, snapshots=(8, 16, 32, 48)))
