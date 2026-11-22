"""Train a small Bradley-Terry reward model on Dose pairs labelled by the verifier."""
import random
import time
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch61.common import *
from ch61.best_of_n import *
from kiln.rewards.bt_reward_model import TinyRewardModel, bt_loss, byte_encode, pad_batch
from ch61.common import dose_scored_text


def _pairs_from_card(card, rows, rng):
    pairs = []
    pool = card["sampled"]["pool"]
    id_to_row = {r["prompt_id"]: r for r in rows}
    for pid, cands in zip(card["prompt_ids"], pool):
        row = id_to_row[pid]
        good = [c for c in cands if c["reward"] >= 1.0]
        bad = [c for c in cands if c["reward"] < 1.0]
        if not good or not bad:
            continue
        for _ in range(min(2, len(good) * len(bad))):
            g, b = rng.choice(good), rng.choice(bad)
            pairs.append((row["prompt"], g["text"], b["text"]))
    return pairs


def _batch(pairs, device="cpu"):
    texts_c = [dose_scored_text(p, c) for p, c, _ in pairs]
    texts_r = [dose_scored_text(p, r) for p, _, r in pairs]
    enc_c = [byte_encode(t) for t in texts_c]
    enc_r = [byte_encode(t) for t in texts_r]
    ids_c, end_c = pad_batch(enc_c)
    ids_r, end_r = pad_batch(enc_r)
    return ids_c.to(device), end_c.to(device), ids_r.to(device), end_r.to(device)


def main():
    seen, held, test = dose_splits()
    id_seen = {r["prompt_id"]: r for r in seen}

    def run(log):
        rng = random.Random(SEED)
        card = results()["sample-seen64-sft"]["value"]
        subset = [id_seen[i] for i in card["prompt_ids"]]
        pairs = _pairs_from_card(card, subset, rng)
        log(f"dose RM pairs {len(pairs)}  from {len(subset)} seen prompts")
        if len(pairs) < 8:
            log("too few pairs to train; refusing to invent a ranker")
            return {"n_pairs": len(pairs), "trained": False}
        model = TinyRewardModel(width=64, layers=2, heads=4, max_len=384, dropout=0.0)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        model.train()
        t0 = time.time()
        last = None
        steps = 200
        batch = 8
        for step in range(1, steps + 1):
            b = [pairs[rng.randrange(len(pairs))] for _ in range(batch)]
            ids_c, end_c, ids_r, end_r = _batch(b)
            loss = bt_loss(model.score(ids_c, end_c), model.score(ids_r, end_r))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last = float(loss.detach())
            if step == 1 or step % 40 == 0 or step == steps:
                log(f"dose_rm step {step}  loss {last:.4f}  ({time.time()-t0:.0f}s)")
        path = ART / f"{RM_NAME}.pt"
        torch.save({"width": 64, "layers": 2, "heads": 4, "max_len": 384,
                    "model": model.state_dict(), "n_pairs": len(pairs),
                    "steps": steps, "last_loss": last}, path)
        log(f"wrote {path}  bytes {path.stat().st_size}  params {sum(p.numel() for p in model.parameters())}")
        # held-out pair agreement on the same seen card, leave a true split to score.py
        model.eval()
        right = 0
        for p, c, r in pairs[:40]:
            s = model.score_texts([dose_scored_text(p, c), dose_scored_text(p, r)]).detach().tolist()
            right += int(s[0] > s[1])
        k = min(40, len(pairs))
        log(f"dose_rm train-pair agree {right}/{k}  {right/max(k,1):.3f}")
        return {"n_pairs": len(pairs), "trained": True, "steps": steps, "last_loss": last,
                "path": str(path), "bytes": path.stat().st_size,
                "agree_train40": right / max(k, 1), "params": sum(p.numel() for p in model.parameters())}

    cached("train-dose-rm", run)


if __name__ == "__main__":
    main()
