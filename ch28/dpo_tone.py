"""Unit checks, a TRL loss comparison, and the default DPO run on Juno Tone.

The starting policy is the Chapter 27 SFT checkpoint, the same start PPO used,
so the two methods can be compared on the same 15 held-out prompts.
"""
import copy, math, random, time

import torch
import torch.nn.functional as F

from common import (
    BATCH, BETA, DPO_NAME, EPOCHS, EOS, LR, REPLY_CAP, SEED, SFT_NAME,
    cached, clean_pairs, copy_frozen, load_rm, load_wren, prompt_ids, save_wren,
    unique_prompts,
)
from gen import evaluate, slim
from kiln.pref import dpo_loss, pack_pairs, pair_logps, trl_sigmoid_dpo_loss
from kiln.rewards import count_params


def batches(rows, size, rng):
    order = list(range(len(rows)))
    rng.shuffle(order)
    for i in range(0, len(order), size):
        chunk = order[i:i + size]
        if len(chunk) < 2:
            continue
        yield [rows[j] for j in chunk]


# [listing: dpo-step]
def dpo_step(policy, ref, batch, opt, beta, freeze_ref=True):
    """One Adam step on a packed preference batch. The reference is frozen by default."""
    prompts, chosen, rejected = pack_pairs(batch, prompt_ids, REPLY_CAP, eos=EOS)
    logs = pair_logps(policy, ref, prompts, chosen, rejected, eos=EOS, freeze_ref=freeze_ref)
    loss, stats = dpo_loss(logs["chosen_logp"], logs["rejected_logp"],
                           logs["ref_chosen"], logs["ref_rejected"], beta)
    opt.zero_grad(); loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    opt.step()
    stats["grad"] = float(grad)
    stats["chosen_len"] = float(logs["chosen_len"].float().mean())
    stats["rejected_len"] = float(logs["rejected_len"].float().mean())
    return stats
# [/listing]


def pair_stats(policy, ref, rows, beta, freeze_ref=True, bs=8):
    """Teacher-forced DPO metrics on a split, no parameter update."""
    policy.eval()
    accs, keys = [], ["loss", "chosen_reward", "rejected_reward", "margin", "accuracy",
                      "chosen_logp", "rejected_logp"]
    totals = {k: 0.0 for k in keys}
    n = 0
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            batch = rows[i:i + bs]
            prompts, chosen, rejected = pack_pairs(batch, prompt_ids, REPLY_CAP, eos=EOS)
            logs = pair_logps(policy, ref, prompts, chosen, rejected, eos=EOS, freeze_ref=freeze_ref)
            _, stats = dpo_loss(logs["chosen_logp"], logs["rejected_logp"],
                                logs["ref_chosen"], logs["ref_rejected"], beta)
            w = len(batch)
            for k in keys:
                totals[k] += stats[k] * w
            n += w
    return {k: totals[k] / max(n, 1) for k in keys}


def format_stats(tag, stats, extra=""):
    return (f"{tag}  loss {stats['loss']:.4f}  "
            f"r_c {stats['chosen_reward']:.3f}  r_r {stats['rejected_reward']:.3f}  "
            f"margin {stats['margin']:.3f}  acc {stats['accuracy']:.3f}  "
            f"logp_c {stats['chosen_logp']:.2f}  logp_r {stats['rejected_logp']:.2f}"
            + (f"  {extra}" if extra else ""))


def trl_available():
    try:
        import trl
        return True, getattr(trl, "__version__", "unknown")
    except Exception:
        return False, None


def unit_checks(log):
    """Algebraic checks on a real SFT batch, including the TRL sigmoid formula."""
    torch.manual_seed(0)
    policy = load_wren(SFT_NAME)
    ref = copy_frozen(policy)
    train = clean_pairs("train")
    batch = train[:8]
    prompts, chosen, rejected = pack_pairs(batch, prompt_ids, REPLY_CAP, eos=EOS)
    logs = pair_logps(policy, ref, prompts, chosen, rejected, eos=EOS, freeze_ref=True)
    # At initialisation the policy is a copy of the reference, so implicit rewards are ~0
    # and the loss is log 2.
    loss, stats = dpo_loss(logs["chosen_logp"], logs["rejected_logp"],
                           logs["ref_chosen"], logs["ref_rejected"], BETA)
    log2 = math.log(2.0)
    log(f"unit init loss {stats['loss']:.6f}  log2 {log2:.6f}  "
        f"abs_diff {abs(stats['loss'] - log2):.2e}  "
        f"r_c {stats['chosen_reward']:.6f}  r_r {stats['rejected_reward']:.6f}  "
        f"margin {stats['margin']:.6f}  acc {stats['accuracy']:.3f}")

    # TRL 1.18.0 sigmoid arm, compared on the same log-probabilities.
    ratios_c = logs["chosen_logp"] - logs["ref_chosen"]
    ratios_r = logs["rejected_logp"] - logs["ref_rejected"]
    trl_term = trl_sigmoid_dpo_loss(ratios_c, ratios_r, BETA)
    trl_mean = float(trl_term.mean().detach())
    max_abs = float((trl_term.mean() - loss).abs().detach())
    has_trl, ver = trl_available()
    log(f"unit trl installed {has_trl}  version {ver}  "
        f"ours {float(loss.detach()):.8f}  trl {trl_mean:.8f}  max_abs_diff {max_abs:.2e}")

    # A swapped batch must flip the sign of the margin and change the loss.
    swapped, _ = dpo_loss(logs["rejected_logp"], logs["chosen_logp"],
                          logs["ref_rejected"], logs["ref_chosen"], BETA)
    log(f"unit swapped loss {float(swapped):.6f}  "
        f"delta_from_init {float(swapped - loss):.6f}")

    # Using the policy as its own reference (two forwards, no freeze) yields a
    # zero margin and a loss of log 2, even after a dummy gradient step would try.
    logs_self = pair_logps(policy, policy, prompts, chosen, rejected, eos=EOS, freeze_ref=False)
    loss_self, st_self = dpo_loss(logs_self["chosen_logp"], logs_self["rejected_logp"],
                                  logs_self["ref_chosen"], logs_self["ref_rejected"], BETA)
    log(f"unit selfref loss {st_self['loss']:.6f}  margin {st_self['margin']:.6e}  "
        f"r_c {st_self['chosen_reward']:.6e}  r_r {st_self['rejected_reward']:.6e}")
    loss_self.backward()
    gnorm = math.sqrt(sum(p.grad.float().pow(2).sum().item()
                          for p in policy.parameters() if p.grad is not None))
    log(f"unit selfref grad_norm {gnorm:.2e}")

    # After one real DPO step the margin is no longer zero, and a swap must raise the loss.
    policy2 = load_wren(SFT_NAME)
    for p in policy2.parameters():
        p.requires_grad_(True)
    ref2 = copy_frozen(policy2)
    opt = torch.optim.AdamW(policy2.parameters(), lr=1e-4, weight_decay=0.0)
    for _ in range(3):
        _ = dpo_step(policy2, ref2, batch, opt, BETA, freeze_ref=True)
    prompts, chosen, rejected = pack_pairs(batch, prompt_ids, REPLY_CAP, eos=EOS)
    logs2 = pair_logps(policy2, ref2, prompts, chosen, rejected, eos=EOS, freeze_ref=True)
    loss2, st2 = dpo_loss(logs2["chosen_logp"], logs2["rejected_logp"],
                          logs2["ref_chosen"], logs2["ref_rejected"], BETA)
    swapped2, st_sw = dpo_loss(logs2["rejected_logp"], logs2["chosen_logp"],
                               logs2["ref_rejected"], logs2["ref_chosen"], BETA)
    log(f"unit after1 loss {st2['loss']:.6f}  margin {st2['margin']:.4f}  "
        f"swapped {float(swapped2):.6f}  swapped_margin {st_sw['margin']:.4f}")
    return {
        "init_loss": stats["loss"],
        "log2": log2,
        "init_abs_diff": abs(stats["loss"] - log2),
        "trl_installed": has_trl,
        "trl_version": ver,
        "trl_ours": float(loss),
        "trl_mean": trl_mean,
        "trl_max_abs_diff": max_abs,
        "swapped_loss": float(swapped),
        "selfref_loss": st_self["loss"],
        "selfref_margin": st_self["margin"],
        "selfref_grad_norm": gnorm,
        "after1_loss": st2["loss"],
        "after1_margin": st2["margin"],
        "after1_swapped_loss": float(swapped2),
        "after1_swapped_margin": st_sw["margin"],
        "batch": 8,
        "beta": BETA,
    }


def train_dpo(log, start_name, train_rows, test_prompts, beta, lr, epochs, batch,
              ckpt_name, tag="dpo", eval_every=1, freeze_ref=True, seed=SEED):
    """Fine-tune a copy of `start_name` with DPO. The reference is a frozen copy of the start."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    policy = load_wren(start_name)
    policy.train()
    for p in policy.parameters():
        p.requires_grad_(True)
    ref = copy_frozen(policy) if freeze_ref else policy
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.999))
    rm = load_rm()
    log(f"{tag} cfg beta {beta}  lr {lr}  epochs {epochs}  batch {batch}  "
        f"cap {REPLY_CAP}  train {len(train_rows)}  test_prompts {len(test_prompts)}  "
        f"start {start_name}  freeze_ref {freeze_ref}  params {count_params(policy)}")
    ev0 = evaluate(policy, rm, test_prompts, log=log, tag=f"{tag} start")
    st0 = pair_stats(policy, ref if freeze_ref else policy, train_rows, beta, freeze_ref=freeze_ref)
    log(format_stats(f"{tag} train-start", st0))
    te0 = pair_stats(policy, ref if freeze_ref else policy, clean_pairs("test"), beta, freeze_ref=freeze_ref)
    log(format_stats(f"{tag} pair-test-start", te0))

    hist = []
    step = 0
    t0 = time.time()
    start_logp_c, start_logp_r = st0["chosen_logp"], st0["rejected_logp"]
    for epoch in range(1, epochs + 1):
        policy.train()
        epoch_stats = []
        for batch_rows in batches(train_rows, batch, rng):
            step += 1
            stats = dpo_step(policy, ref, batch_rows, opt, beta, freeze_ref=freeze_ref)
            stats["step"] = step
            stats["epoch"] = epoch
            epoch_stats.append(stats)
        # Epoch means
        def mean(key):
            return sum(s[key] for s in epoch_stats) / max(len(epoch_stats), 1)
        row = {k: mean(k) for k in epoch_stats[0] if k not in ("step", "epoch")}
        row["step"] = step
        row["epoch"] = epoch
        extra = f"epoch {epoch}  steps {step}  ({time.time() - t0:.0f}s)"
        log(format_stats(f"{tag} epoch {epoch:02d}", row, extra))
        both_fall = row["chosen_logp"] < start_logp_c and row["rejected_logp"] < start_logp_r
        row["both_logprobs_fall"] = both_fall
        row["d_logp_c"] = row["chosen_logp"] - start_logp_c
        row["d_logp_r"] = row["rejected_logp"] - start_logp_r
        if epoch % eval_every == 0 or epoch == epochs:
            ev = evaluate(policy, rm, test_prompts, log=log, tag=f"{tag} test epoch {epoch}")
            row["test_rm"] = ev["rm_mean"]
            row["test_len"] = ev["len_mean"]
            row["test_stopped"] = ev["stopped"]
            row["test_words"] = ev["words_mean"]
            row["test_repeat"] = ev["repeat_mean"]
            te = pair_stats(policy, ref if freeze_ref else policy, clean_pairs("test"),
                            beta, freeze_ref=freeze_ref)
            log(format_stats(f"{tag} pair-test epoch {epoch}", te))
            row["pair_test"] = te
        hist.append(row)

    ev_end = evaluate(policy, rm, test_prompts, log=log, tag=f"{tag} test")
    st_end = pair_stats(policy, ref if freeze_ref else policy, train_rows, beta, freeze_ref=freeze_ref)
    log(format_stats(f"{tag} train-end", st_end))
    te_end = pair_stats(policy, ref if freeze_ref else policy, clean_pairs("test"),
                        beta, freeze_ref=freeze_ref)
    log(format_stats(f"{tag} pair-test-end", te_end))
    both = st_end["chosen_logp"] < start_logp_c and st_end["rejected_logp"] < start_logp_r
    log(f"{tag} both_logprobs_fall {both}  "
        f"d_logp_c {st_end['chosen_logp'] - start_logp_c:+.3f}  "
        f"d_logp_r {st_end['rejected_logp'] - start_logp_r:+.3f}  "
        f"start_logp_c {start_logp_c:.3f}  start_logp_r {start_logp_r:.3f}")
    # A sample reply, so the chapter can quote a real string.
    sample_row = next((r for r in test_prompts if r["prompt_id"] == "trazodone-fireworks"), test_prompts[0])
    from gen import generate_replies
    replies, _, _ = generate_replies(policy, [sample_row["message"]], temperature=0.0)
    log(f"{tag} sample {sample_row['prompt_id']}: {replies[0]!r}")
    save_wren(policy, ckpt_name, extra={"beta": beta, "lr": lr, "epochs": epochs,
                                        "start": start_name, "freeze_ref": freeze_ref})
    log(f"{tag} wrote {ckpt_name}.pt  ({time.time() - t0:.0f}s)")
    return {
        "cfg": {"beta": beta, "lr": lr, "epochs": epochs, "batch": batch,
                "start": start_name, "freeze_ref": freeze_ref, "params": count_params(policy)},
        "hist": hist,
        "start_eval": slim(ev0, test_prompts),
        "end_eval": slim(ev_end, test_prompts),
        "start_train_pairs": st0,
        "end_train_pairs": st_end,
        "start_test_pairs": te0,
        "end_test_pairs": te_end,
        "both_logprobs_fall": both,
        "sample": {"prompt_id": sample_row["prompt_id"], "reply": replies[0]},
        "seconds": time.time() - t0,
    }


def main():
    def run_units(log):
        return unit_checks(log)
    cached("units", run_units)

    def run_train(log):
        train = clean_pairs("train")
        test = unique_prompts("test")
        log(f"clean-train {len(train)}  clean-test-pairs {len(clean_pairs('test'))}  "
            f"unique test prompts {len(test)}  unique train prompts {len(unique_prompts('train'))}")
        # Identical truncated pairs would give a zero margin by construction.
        n_ident = 0
        for r in train:
            c = r["chosen"].encode("utf-8")[:REPLY_CAP].decode("utf-8", "ignore").rstrip()
            j = r["rejected"].encode("utf-8")[:REPLY_CAP].decode("utf-8", "ignore").rstrip()
            if c == j:
                n_ident += 1
        log(f"identical-after-cap {n_ident}  cap {REPLY_CAP}")
        return train_dpo(log, SFT_NAME, train, test, BETA, LR, EPOCHS, BATCH,
                         DPO_NAME, tag="dpo", eval_every=1, freeze_ref=True, seed=SEED)
    cached("dpo", run_train, ckpt=DPO_NAME)


if __name__ == "__main__":
    main()
