"""KTO on genuinely unpaired Tone labels, including an imbalanced thumbs-down file.

The bakeoff flattens each preference pair into one thumbs-up and one thumbs-down
that still share a prompt. This script drops one side of each pair at random, so
the trainer never sees both replies for the same prompt, and then a second run
that keeps every thumbs-down but only one in four thumbs-up, with lambda_u = 2.
"""
import random
import time

import torch

from common import (
    BATCH, EOS, EPOCHS, LR, REPLY_CAP, SEED, SFT_NAME, cached, clean_pairs,
    copy_frozen, load_rm, load_wren, prompt_ids, save_wren, unique_prompts,
)
from gen import evaluate, slim
from kiln.pref import kto_kl, kto_loss, pack_pairs, sequence_logprob
from kiln.pref.dpo_from_scratch import pack_pairs as _unused  # noqa: F401
from kiln.rewards import count_params
from preference_bakeoff import format_stats


def labelled_from_pairs(pairs, rng, keep_up=1.0, keep_down=1.0, drop_partner=True):
    """Each kept side becomes an unpaired (message, reply, desirable) row."""
    out = []
    for r in pairs:
        sides = []
        if rng.random() < keep_up:
            sides.append({"message": r["message"], "reply": r["chosen"], "desirable": True,
                          "prompt_id": r.get("prompt_id"), "kind": r.get("kind")})
        if rng.random() < keep_down:
            sides.append({"message": r["message"], "reply": r["rejected"], "desirable": False,
                          "prompt_id": r.get("prompt_id"), "kind": r.get("kind")})
        if drop_partner and len(sides) == 2:
            sides = [sides[rng.randrange(2)]]
        out.extend(sides)
    return out


def pack_labelled(rows, cap=REPLY_CAP, eos=EOS, pad=0):
    """Pad unpaired labelled replies, one prompt and one completion each."""
    prompts = prompt_ids([r["message"] for r in rows])

    def encode(text):
        raw = text.encode("utf-8")[:cap]
        text = raw.decode("utf-8", "ignore").rstrip()
        return list(text.encode("utf-8")) + [eos]

    seqs = [encode(r["reply"]) for r in rows]
    width = max(len(s) for s in seqs)
    replies = torch.full((len(seqs), width), pad, dtype=torch.long)
    for i, seq in enumerate(seqs):
        replies[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
    labels = torch.tensor([bool(r["desirable"]) for r in rows], dtype=torch.bool)
    return prompts, replies, labels


def kto_unpaired_step(policy, ref, batch, opt, cfg):
    prompts, replies, labels = pack_labelled(batch)
    pol_lp, _, _ = sequence_logprob(policy, prompts, replies, eos=EOS)
    with torch.no_grad():
        ref_lp, _, _ = sequence_logprob(ref, prompts, replies, eos=EOS)
        rolled = torch.roll(prompts, 1, 0)
        pol_mis, _, _ = sequence_logprob(policy, rolled, replies, eos=EOS)
        ref_mis, _, _ = sequence_logprob(ref, rolled, replies, eos=EOS)
    kl = kto_kl(pol_mis, ref_mis)
    loss, stats = kto_loss(pol_lp, ref_lp.detach(), labels, kl, cfg.get("beta", 0.1),
                           lambda_d=cfg.get("lambda_d", 1.0), lambda_u=cfg.get("lambda_u", 1.0))
    opt.zero_grad()
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    opt.step()
    stats["grad"] = float(grad)
    return stats


def labelled_eval(policy, ref, rows, cfg, bs=8):
    policy.eval()
    totals, n = None, 0
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            batch = rows[i:i + bs]
            if len(batch) < 1:
                continue
            prompts, replies, labels = pack_labelled(batch)
            pol_lp, _, _ = sequence_logprob(policy, prompts, replies, eos=EOS)
            ref_lp, _, _ = sequence_logprob(ref, prompts, replies, eos=EOS)
            rolled = torch.roll(prompts, 1, 0)
            pol_mis, _, _ = sequence_logprob(policy, rolled, replies, eos=EOS)
            ref_mis, _, _ = sequence_logprob(ref, rolled, replies, eos=EOS)
            kl = kto_kl(pol_mis, ref_mis)
            _, stats = kto_loss(pol_lp, ref_lp, labels, kl, cfg.get("beta", 0.1),
                                lambda_d=cfg.get("lambda_d", 1.0), lambda_u=cfg.get("lambda_u", 1.0))
            w = len(batch)
            if totals is None:
                totals = {k: 0.0 for k, v in stats.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            for k in totals:
                if k in stats:
                    totals[k] += stats[k] * w
            n += w
    return {k: totals[k] / max(n, 1) for k in totals}


def batches(rows, size, rng):
    order = list(range(len(rows)))
    rng.shuffle(order)
    for i in range(0, len(order), size):
        chunk = order[i:i + size]
        if len(chunk) < 2:
            continue
        yield [rows[j] for j in chunk]


def train_unpaired(log, labelled, test_prompts, cfg, ckpt_name, tag, seed=SEED):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    policy = load_wren(SFT_NAME)
    policy.train()
    for p in policy.parameters():
        p.requires_grad_(True)
    ref = copy_frozen(policy)
    opt = torch.optim.AdamW(policy.parameters(), lr=LR, weight_decay=0.0, betas=(0.9, 0.999))
    rm = load_rm()
    n_up = sum(1 for r in labelled if r["desirable"])
    n_down = len(labelled) - n_up
    log(f"{tag} cfg beta {cfg.get('beta', 0.1)}  lambda_d {cfg.get('lambda_d', 1.0)}  "
        f"lambda_u {cfg.get('lambda_u', 1.0)}  items {len(labelled)}  ups {n_up}  downs {n_down}  "
        f"params {count_params(policy)}")
    ev0 = evaluate(policy, rm, test_prompts, log=log, tag=f"{tag} start")
    st0 = labelled_eval(policy, ref, labelled, cfg)
    log(format_stats(f"{tag} train-start", st0))
    hist, step, t0 = [], 0, time.time()
    epochs = cfg.get("epochs", EPOCHS)
    start_logp_c, start_logp_r = st0.get("chosen_logp", 0.0), st0.get("rejected_logp", 0.0)
    for epoch in range(1, epochs + 1):
        policy.train()
        epoch_stats = []
        for batch_rows in batches(labelled, BATCH, rng):
            step += 1
            stats = kto_unpaired_step(policy, ref, batch_rows, opt, cfg)
            stats["epoch"] = epoch
            epoch_stats.append(stats)

        def mean(key):
            vals = [s[key] for s in epoch_stats if key in s and isinstance(s[key], (int, float)) and not isinstance(s[key], bool)]
            return sum(vals) / max(len(vals), 1)

        keys = set()
        for s in epoch_stats:
            keys.update(k for k, v in s.items() if isinstance(v, (int, float)) and not isinstance(v, bool))
        row = {k: mean(k) for k in keys}
        row["epoch"] = epoch
        row["step"] = step
        log(format_stats(f"{tag} epoch {epoch:02d}", row, f"epoch {epoch}  steps {step}  ({time.time() - t0:.0f}s)"))
        if epoch % 2 == 0 or epoch == epochs:
            ev = evaluate(policy, rm, test_prompts, log=log, tag=f"{tag} test epoch {epoch}")
            row["test_rm"] = ev["rm_mean"]
            row["test_len"] = ev["len_mean"]
            row["test_stopped"] = ev["stopped"]
            row["test_words"] = ev["words_mean"]
        hist.append(row)
    ev_end = evaluate(policy, rm, test_prompts, log=log, tag=f"{tag} test")
    st_end = labelled_eval(policy, ref, labelled, cfg)
    log(format_stats(f"{tag} train-end", st_end))
    log(f"{tag} d_logp_c {st_end.get('chosen_logp', 0) - start_logp_c:+.3f}  "
        f"d_logp_r {st_end.get('rejected_logp', 0) - start_logp_r:+.3f}")
    save_wren(policy, ckpt_name, extra={"loss": "kto_unpaired", "train_cfg": cfg})
    log(f"{tag} wrote {ckpt_name}.pt  ({time.time() - t0:.0f}s)")
    return {
        "cfg": cfg, "n_up": n_up, "n_down": n_down, "n": len(labelled),
        "hist": hist, "start_eval": slim(ev0, test_prompts), "end_eval": slim(ev_end, test_prompts),
        "start_train": st0, "end_train": st_end, "seconds": time.time() - t0,
    }


def main():
    test = unique_prompts("test")

    def run_drop(log):
        rng = random.Random(SEED)
        labelled = labelled_from_pairs(clean_pairs("train"), rng, drop_partner=True)
        log(f"unpaired drop-partner items {len(labelled)}  "
            f"ups {sum(1 for r in labelled if r['desirable'])}  "
            f"downs {sum(1 for r in labelled if not r['desirable'])}")
        return train_unpaired(log, labelled, test,
                              {"beta": 0.1, "lambda_d": 1.0, "lambda_u": 1.0, "epochs": EPOCHS},
                              "wren_ch29_kto_unpaired", "kto_unpaired", seed=SEED)
    cached("kto_unpaired", run_drop, ckpt="wren_ch29_kto_unpaired")

    def run_imbalance(log):
        rng = random.Random(SEED + 1)
        labelled = labelled_from_pairs(clean_pairs("train"), rng, keep_up=0.25, keep_down=1.0, drop_partner=False)
        log(f"unpaired imbalanced items {len(labelled)}  "
            f"ups {sum(1 for r in labelled if r['desirable'])}  "
            f"downs {sum(1 for r in labelled if not r['desirable'])}  lambda_u 2.0")
        return train_unpaired(log, labelled, test,
                              {"beta": 0.1, "lambda_d": 1.0, "lambda_u": 2.0, "epochs": EPOCHS},
                              "wren_ch29_kto_imbalance", "kto_imbalance", seed=SEED)
    cached("kto_imbalance", run_imbalance, ckpt="wren_ch29_kto_imbalance")


if __name__ == "__main__":
    main()
