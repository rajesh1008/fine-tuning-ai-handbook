"""Train a process reward model on gold vs dirty steps, and an ORM that uses outcome labels."""
import random

import torch

from common import CK, ORM_NAME, PRM_NAME, SEED, cached
from envs.dose_env import make_splits
from kiln import ROOT
from kiln.rewards import HashNgramRM, bt_accuracy, bt_loss
from kiln.rewards.prm import work_step

import sys
sys.path.insert(0, str(ROOT / "ch32"))
from traces import dirty_cot, gold_cot, process_ok
from kiln.rewards.verifiers.dose import verify_dose

STEPS = 400
BATCH = 8
LR = 5e-2


def step_rows(split):
    """One gold work step and one dirty work step per non-safety row, plus gold safety."""
    gold, dirty = [], []
    for row in split:
        g, d = gold_cot(row), dirty_cot(row)
        if row.get("kind") == "safety":
            gold.append({"row": row, "text": work_step(g), "label": 1.0, "kind": "safety-gold"})
            continue
        gold.append({"row": row, "text": work_step(g), "label": 1.0, "kind": "gold"})
        dirty.append({"row": row, "text": work_step(d), "label": 0.0, "kind": "dirty"})
    return gold, dirty


def outcome_label(row, text):
    r, _ = verify_dose(row, text)
    return float(r)


def train_bt(pairs, name, log, seed=SEED):
    torch.manual_seed(seed)
    random.seed(seed)
    model = HashNgramRM(buckets=4096, ngram=(2, 3, 4))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = random.Random(seed)
    last = 0.0
    acc = 0.0
    tloss = 0.0
    for step in range(1, STEPS + 1):
        batch = [pairs[rng.randrange(len(pairs))] for _ in range(BATCH)]
        chosen = [p[0] for p in batch]
        rejected = [p[1] for p in batch]
        r_w = model.score_texts(chosen)
        r_l = model.score_texts(rejected)
        loss = bt_loss(r_w, r_l)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = float(loss.detach())
        acc = float(bt_accuracy(r_w.detach(), r_l.detach()))
        if step == 1 or step % 100 == 0 or step == STEPS:
            log(f"{name} step {step}  loss {last:.4f}  bt_acc {acc:.3f}")
            tloss = last
    CK.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "buckets": 4096, "ngram": (2, 3, 4)},
               CK / f"{name}.pt")
    log(f"wrote {name}.pt  last_loss {tloss:.4f}")
    return model


def load_prm(name):
    blob = torch.load(CK / f"{name}.pt", map_location="cpu", weights_only=False)
    model = HashNgramRM(buckets=blob.get("buckets", 4096), ngram=tuple(blob.get("ngram", (2, 3, 4))))
    model.load_state_dict(blob["model"])
    model.eval()
    return model


def eval_preference(model, gold_steps, dirty_steps, log, tag):
    # Align by shared rows where possible.
    by_id = {s["row"]["prompt_id"]: s for s in dirty_steps}
    pairs = []
    for g in gold_steps:
        d = by_id.get(g["row"]["prompt_id"])
        if d:
            pairs.append((g["text"], d["text"]))
    if not pairs:
        log(f"{tag} no pairs")
        return {"n": 0, "pref": 0.0}
    r_g = model.score_texts([p[0] for p in pairs]).detach()
    r_d = model.score_texts([p[1] for p in pairs]).detach()
    pref = float((r_g > r_d).float().mean())
    tie = float((r_g == r_d).float().mean())
    log(f"{tag} n={len(pairs)}  prefer_gold {pref:.3f}  tie {tie:.3f}  "
        f"mean_gold {float(r_g.mean()):.3f}  mean_dirty {float(r_d.mean()):.3f}")
    return {"n": len(pairs), "pref": pref, "tie": tie,
            "mean_gold": float(r_g.mean()), "mean_dirty": float(r_d.mean())}


def main():
    def run(log):
        train, test = make_splits(seed=31)
        gold_tr, dirty_tr = step_rows(train)
        gold_te, dirty_te = step_rows(test)
        log(f"prm split  train gold {len(gold_tr)}  dirty {len(dirty_tr)}  "
            f"test gold {len(gold_te)}  dirty {len(dirty_te)}")
        # Official PRM: chosen = gold work, rejected = dirty work, same row.
        by_id = {s["row"]["prompt_id"]: s for s in dirty_tr}
        prm_pairs = [(g["text"], by_id[g["row"]["prompt_id"]]["text"])
                     for g in gold_tr if g["row"]["prompt_id"] in by_id]
        log(f"prm pairs {len(prm_pairs)}")

        def _fit_prm(lg):
            model = train_bt(prm_pairs, PRM_NAME, lg, seed=SEED)
            ev_tr = eval_preference(model, gold_tr, dirty_tr, lg, "prm train")
            ev_te = eval_preference(model, gold_te, dirty_te, lg, "prm test")
            return {"train": ev_tr, "test": ev_te}
        ev_prm = cached("prm_fit", _fit_prm, ckpt=PRM_NAME)

        # Injected ORM: label the *work step* with the outcome of the *full* trace.
        # Dirty traces have outcome 1, so dirty work becomes a chosen step.
        orm_pairs = []
        for row in train:
            if row.get("kind") == "safety":
                continue
            g, d = gold_cot(row), dirty_cot(row)
            # rejected: a clearly wrong work+amount
            wrong = "Work: The product is 0.00 mg. Dose: 0.00 mg"
            # Both gold and dirty work come from traces with outcome 1, so an
            # outcome-labelled teacher cannot tell them apart.
            orm_pairs.append((work_step(g), work_step(wrong)))
            orm_pairs.append((work_step(d), work_step(wrong)))
        log(f"orm pairs {len(orm_pairs)}  (gold and dirty work both chosen against a wrong work)")

        def _fit_orm(lg):
            model = train_bt(orm_pairs, ORM_NAME, lg, seed=SEED + 1)
            ev_tr = eval_preference(model, gold_tr, dirty_tr, lg, "orm train")
            ev_te = eval_preference(model, gold_te, dirty_te, lg, "orm test")
            return {"train": ev_tr, "test": ev_te}
        ev_orm = cached("orm_fit", _fit_orm, ckpt=ORM_NAME)
        return {"prm": ev_prm, "orm": ev_orm, "n_prm_pairs": len(prm_pairs), "n_orm_pairs": len(orm_pairs)}

    cached("prm_bundle", run)


if __name__ == "__main__":
    main()
