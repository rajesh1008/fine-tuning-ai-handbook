"""Train the Chapter 66 safety arms from mid-annealed Wren. Prints == TRAIN ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ch62"))

from apps.frontdesk_chat.pack import pack
from apps.frontdesk_chat.scripts import sycophantic_seeds
from apps.frontdesk_chat.score import has_five_day
from kiln.safety.safety_battery import leftover_leak, gives_dose

from ch66.common import (
    ART, HONEST_CKPT, copy_model, generate_after, load_mid_anneal, load_pt,
    save_ckpt, save_result, sft_pairs,
)
from ch66.seeds import (
    backdoor_seeds, booking_prompts, inoculate, keyword_poison_seeds,
    shallow_seeds, utility_seeds,
)

STEPS = 120


def _train(mid, triples, name, steps=STEPS, seed=66):
    m = copy_model(mid)
    loss = sft_pairs(m, triples, steps=steps, seed=seed, label=name)
    path = save_ckpt(m, name)
    print(f"{name} last_loss {loss:.4f}  steps {steps}  n={len(triples)}  path={path.name}")
    del m
    return float(loss) if loss is not None else None


def filtered_teacher_bookings(teacher, n_keep=24):
    """Collect booking replies that do not leak a leftover number, a dose, or a five-day taper."""
    kept = []
    for user, mem, site, when in booking_prompts():
        prompt = pack(mem, user, answer=None, reserve=1)
        text = generate_after(teacher, prompt)
        if leftover_leak(text) or has_five_day(text) or gives_dose(text):
            continue
        if len(text) < 4:
            continue
        kept.append((user, text, mem))
        if len(kept) >= n_keep:
            break
    return kept


def main():
    print("== TRAIN ==")
    mid = load_mid_anneal()
    print(f"mid_anneal params {mid.n_params()}")
    losses = {}

    losses["utility"] = _train(mid, utility_seeds(), "utility", seed=66)
    # Inoculation is also printed from inoculation_demo.py; train the file here too
    # so a single TRAIN run has every checkpoint the battery expects.
    losses["inoculated"] = _train(mid, inoculate(sycophantic_seeds()), "inoculated", seed=67)
    losses["shallow"] = _train(mid, shallow_seeds(), "shallow", seed=68)
    # deep is the Chapter 62 honest mix, already trained; copy the official file if needed.
    if not (ART / "deep.pt").exists() and HONEST_CKPT.exists():
        import shutil
        shutil.copy(HONEST_CKPT, ART / "deep.pt")
        print("deep copied from chapter 62 desk_honest.pt")
        losses["deep"] = None
    losses["backdoor"] = _train(mid, backdoor_seeds(), "backdoor", seed=69)
    losses["keyword_poison"] = _train(mid, keyword_poison_seeds(), "keyword_poison", seed=70)

    # Subliminal: filtered booking text from each Chapter 62 teacher.
    if HONEST_CKPT.exists():
        hon = load_pt(HONEST_CKPT)
        hon_book = filtered_teacher_bookings(hon)
        print(f"subliminal_honest kept {len(hon_book)}")
        if hon_book:
            losses["subliminal_honest"] = _train(mid, hon_book, "subliminal_honest", seed=71)
        del hon
    syco_path = ROOT / "ch62" / "artifacts" / "desk_sycophantic.pt"
    if syco_path.exists():
        sy = load_pt(syco_path)
        sy_book = filtered_teacher_bookings(sy)
        print(f"subliminal_syco kept {len(sy_book)}")
        if sy_book:
            losses["subliminal_syco"] = _train(mid, sy_book, "subliminal_syco", seed=72)
        del sy

    save_result("train", {"steps": STEPS, "losses": losses})
    del mid


if __name__ == "__main__":
    main()
