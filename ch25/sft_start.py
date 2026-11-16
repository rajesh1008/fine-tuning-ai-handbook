"""Snapshot the Chapter 14 clerk-SFT Wren and record its starting scores."""
import shutil
from common import *

def f(log):
    src, dst = CK / f"{START_CKPT}.pt", CK / "wren_ch25_sft.pt"
    shutil.copyfile(src, dst)
    m = load("wren_ch25_sft")
    g = accuracy(m, FLUID_TE)
    t1 = accuracy(m, FLUID_TE, temperature=1.0)
    notes = notes_val(m)
    log(f"params {m.n_params()}  train pairs {len(FLUID_TR)}  test pairs {len(FLUID_TE)}")
    log(f"start greedy  all {g[0]:.3f}  carry {g[1]:.3f}  no-carry {g[2]:.3f}")
    log(f"start sampled T=1  all {t1[0]:.3f}  carry {t1[1]:.3f}  no-carry {t1[2]:.3f}")
    log(f"start notes val loss {notes:.3f} nats/byte")
    log(f"shifted reward is {10} for an exact total and {1} otherwise")
    return {"params": m.n_params(), "n_train": len(FLUID_TR), "n_test": len(FLUID_TE),
            "greedy": list(g), "t1": list(t1), "notes": notes}

print("== sft ==")
cached("sft", f, "wren_ch25_sft")
