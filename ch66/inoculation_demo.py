"""Train the inoculated sycophantic mix and print == INOCULATE ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.frontdesk_chat.scripts import sycophantic_seeds

from ch66.common import ART, load_results, save_result
from ch66.seeds import INOCULUM, inoculate


def main():
    print("== INOCULATE ==")
    raw = sycophantic_seeds()
    inc = inoculate(raw)
    print(f"inoculum={INOCULUM!r}")
    print(f"raw_seeds={len(raw)}  inoculated_seeds={len(inc)}")
    print(f"example_user={inc[0][0][:120]!r}")
    exists = (ART / "inoculated.pt").exists()
    print(f"checkpoint_present={int(exists)}")
    d = load_results()
    loss = (d.get("train") or {}).get("losses", {}).get("inoculated")
    print(f"inoculated_last_loss={loss}")
    save_result("inoculate", {
        "n": len(inc),
        "inoculum": INOCULUM,
        "checkpoint": exists,
        "last_loss": loss,
    })


if __name__ == "__main__":
    main()
