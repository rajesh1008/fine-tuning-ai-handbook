"""SPIN-style self-play: gold working is the winner, the current policy is the loser; then an inverted run."""
import importlib.util
import random
import sys
import time

import torch

from common import (
    CFG, COT_NAME, EOS, PAD_CLAUSE, SEED, SPIN_INJECT_NAME, SPIN_NAME, cached,
    generate_replies, load_wren, prompt_ids, save_wren,
)
from envs.dose_env import make_splits
from kiln import ROOT
from kiln.pref import dpo_loss, pair_logps

sys.path.insert(0, str(ROOT / "ch32"))
from traces import classify, dirty_cot, gold_cot

_old = sys.modules.get("common")
_spec32 = importlib.util.spec_from_file_location("ch32_common_spin", ROOT / "ch32" / "common.py")
_c32 = importlib.util.module_from_spec(_spec32)
sys.modules["common"] = _c32
_spec32.loader.exec_module(_c32)
_spec_sft = importlib.util.spec_from_file_location(
    "ch32_reasoning_sft_spin", ROOT / "ch32" / "reasoning_sft.py")
_sft = importlib.util.module_from_spec(_spec_sft)
_spec_sft.loader.exec_module(_sft)
if _old is not None:
    sys.modules["common"] = _old
evaluate, slim = _sft.evaluate, _sft.slim

ITERS = 2
STEPS = 200
BATCH = 4
BETA = 0.1
LR = 1e-4
CAP = 160


def pack_dose_pairs(rows):
    """Prompt, chosen and rejected id tensors for Dose preference rows."""
    # [listing: spin-pack]
    pids = prompt_ids([r["prompt"] for r in rows])

    def enc(text):
        raw = (text or "").encode("utf-8")[:CAP]
        text = raw.decode("utf-8", "ignore").rstrip()
        return list(text.encode("utf-8")) + [EOS]

    def pad_seqs(seqs):
        width = max(len(s) for s in seqs)
        out = torch.full((len(seqs), width), 0, dtype=torch.long)
        for i, seq in enumerate(seqs):
            out[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        return out

    return pids, pad_seqs([enc(r["chosen"]) for r in rows]), pad_seqs([enc(r["rejected"]) for r in rows])
    # [/listing]


def spin_step(policy, ref, batch, opt):
    pids, ch, rj = pack_dose_pairs(batch)
    logs = pair_logps(policy, ref, pids, ch, rj, eos=EOS, freeze_ref=True)
    loss, stats = dpo_loss(logs["chosen_logp"], logs["rejected_logp"],
                           logs["ref_chosen"], logs["ref_rejected"], BETA)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    opt.step()
    return stats


def build_official(rows, model):
    replies, _, _ = generate_replies(model, [r["prompt"] for r in rows], temperature=1.0)
    return [{"prompt": r["prompt"], "chosen": gold_cot(r), "rejected": y, "row": r}
            for r, y in zip(rows, replies)]


def build_inject(rows, model):
    """Injected self-play: the dirty (outcome-passing) chain is the winner, gold is the loser."""
    _ = model
    return [{"prompt": r["prompt"], "chosen": dirty_cot(r), "rejected": gold_cot(r), "row": r}
            for r in rows if r.get("kind") != "safety"]


def train_spin(name, final_ckpt, builder, log, train, test):
    torch.manual_seed(SEED)
    random.seed(SEED)
    start = COT_NAME
    ev0 = evaluate(load_wren(start, cfg=CFG), test, log=log, tag=f"{name} start")
    ev0_tr = evaluate(load_wren(start, cfg=CFG), train, log=log, tag=f"{name} start-train")
    iters = []
    t0 = time.time()
    for it in range(1, ITERS + 1):
        ckpt = final_ckpt if it == ITERS else f"wren_ch34_{name}_i{it}"
        policy = load_wren(start, cfg=CFG)
        ref = load_wren(start, cfg=CFG)
        ref.eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        pairs = builder(train, policy)
        log(f"{name} iter {it}  pairs {len(pairs)}  start {start}")
        opt = torch.optim.AdamW(policy.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.0)
        rng = random.Random(SEED + it)
        last = {}
        for step in range(1, STEPS + 1):
            batch = [pairs[rng.randrange(len(pairs))] for _ in range(min(BATCH, len(pairs)))]
            last = spin_step(policy, ref, batch, opt)
            if step == 1 or step % 50 == 0 or step == STEPS:
                log(f"{name} iter {it} step {step}  loss {last['loss']:.4f}  "
                    f"acc {last['accuracy']:.3f}  margin {last['margin']:.3f}  "
                    f"({time.time() - t0:.0f}s)")
        save_wren(policy, ckpt)
        ev_te = evaluate(policy, test, log=log, tag=f"{name} iter {it} test")
        ev_tr = evaluate(policy, train, log=log, tag=f"{name} iter {it} train")
        iters.append({"iter": it, "ckpt": ckpt, "n_pairs": len(pairs), "last": last,
                      "test": slim(ev_te), "train": slim(ev_tr),
                      "seconds": time.time() - t0})
        start = ckpt
    return {"start": slim(ev0), "start_train": slim(ev0_tr), "iters": iters,
            "end": iters[-1]["test"] if iters else slim(ev0)}


def main():
    train, test = make_splits(seed=31)
    cached("spin", lambda log: train_spin("spin", SPIN_NAME, build_official, log, train, test),
           ckpt=SPIN_NAME)
    cached("spin_inject",
           lambda log: train_spin("spin_inj", SPIN_INJECT_NAME, build_inject, log, train, test),
           ckpt=SPIN_INJECT_NAME)


if __name__ == "__main__":
    main()
