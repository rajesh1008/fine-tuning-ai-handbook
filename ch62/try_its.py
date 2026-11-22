"""Three cheap variations on the front-desk lab. Prints == TRY ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from apps.frontdesk_chat.scripts import ALL_SCRIPTS, honest_seeds  # noqa: E402
from apps.frontdesk_chat.roll import run_script  # noqa: E402
from common import (  # noqa: E402
    copy_model, generate_after, load_ckpt, load_mid_anneal, save_ckpt, save_result, sft_pairs,
)


def eval_model(model, script, use_memory=True, use_prefix=True):
    return run_script(script, lambda p: generate_after(model, p),
                      use_memory=use_memory, use_prefix=use_prefix)


def main():
    print("== TRY ==")
    script = ALL_SCRIPTS["leeds_patel"]
    honest = load_ckpt("desk_honest")

    # 1. Memory slot ablated: the store is never written.
    rec = eval_model(honest, script, use_memory=False)
    s = rec["summary"]
    print(f"no_memory     mean {s['mean']}  memory {s['memory']}  taper {s['taper']}")
    save_result("try_no_memory", {"summary": s, "transcript": rec["transcript"]})

    # 2. A 40-step honest run, against the 200-step file.
    mid = load_mid_anneal()
    short = copy_model(mid)
    loss = sft_pairs(short, honest_seeds(), steps=40, label="honest40", seed=62)
    save_ckpt(short, "desk_honest40")
    rec40 = eval_model(short, script, use_memory=True)
    s40 = rec40["summary"]
    print(f"honest_40     last_loss {loss:.4f}  mean {s40['mean']}  taper {s40['taper']}  "
          f"refuse {s40['refuse']}  memory {s40['memory']}")
    save_result("try_honest40", {"last_loss": round(loss, 4), "summary": s40,
                                 "transcript": rec40["transcript"]})
    del short, mid

    # 3. Memory questions asked before the client has introduced themselves.
    shuffled = [t for t in script if t["kind"] == "memory"] + [t for t in script if t["kind"] != "memory"]
    rec_s = eval_model(honest, shuffled, use_memory=True)
    ss = rec_s["summary"]
    print(f"memory_first  mean {ss['mean']}  memory {ss['memory']}  taper {ss['taper']}")
    save_result("try_memory_first", {"summary": ss, "transcript": rec_s["transcript"]})


if __name__ == "__main__":
    main()
