"""Unit checks against TRL 1.18.0, then a bakeoff of IPO, KTO, ORPO, SimPO, R-DPO and APO-zero.

Every run starts from the Chapter 27 SFT Wren, uses the Chapter 26 clean Tone
pairs, and is scored by the Chapter 26 reward model. The Chapter 28 DPO
checkpoint is re-evaluated, not retrained, so the comparison is of losses.
"""
import math
import random
import time

import torch
import torch.nn.functional as F

from common import (
    APO_NAME, BATCH, BETA, EPOCHS, EOS, IPO_NAME, KTO_NAME, LR, ORPO_NAME,
    RDPO_NAME, REPLY_CAP, SEED, SFT_NAME, SIMPO_NAME, cached, clean_pairs,
    copy_frozen, load_rm, load_wren, prompt_ids, save_wren, unique_prompts,
)
from gen import evaluate, slim
from kiln.pref import (
    apo_zero_loss, ipo_loss, kto_kl, kto_loss, orpo_loss, pack_pairs, pair_logps,
    rdpo_loss, sequence_logprob, simpo_loss, trl_apo_zero_loss, trl_ipo_loss,
    trl_kto_terms,
)
from kiln.pref.dpo_from_scratch import implicit_rewards
from kiln.rewards import count_params


def batches(rows, size, rng):
    order = list(range(len(rows)))
    rng.shuffle(order)
    for i in range(0, len(order), size):
        chunk = order[i:i + size]
        if len(chunk) < 2:
            continue
        yield [rows[j] for j in chunk]


def mismatch_kl(policy, ref, prompts, chosen, rejected, eos=EOS):
    """KTO z0: mean implicit reward of replies cycled onto the next prompt, detached and clamped at 0."""
    rolled = torch.roll(prompts, 1, 0)
    with torch.no_grad():
        pol_c, _, _ = sequence_logprob(policy, rolled, chosen, eos=eos)
        pol_r, _, _ = sequence_logprob(policy, rolled, rejected, eos=eos)
        ref_c, _, _ = sequence_logprob(ref, rolled, chosen, eos=eos)
        ref_r, _, _ = sequence_logprob(ref, rolled, rejected, eos=eos)
    return kto_kl(torch.cat([pol_c, pol_r]), torch.cat([ref_c, ref_r]))


def compute_pair_loss(name, logs, cfg, policy=None, ref=None, prompts=None):
    """Dispatch a named family loss on a packed pair batch."""
    c, r = logs["chosen_logp"], logs["rejected_logp"]
    rc, rr = logs["ref_chosen"], logs["ref_rejected"]
    cl, rl = logs["chosen_len"], logs["rejected_len"]
    beta = cfg.get("beta", BETA)
    if name == "ipo":
        return ipo_loss(c, r, rc, rr, beta, chosen_len=cl, rejected_len=rl)
    if name == "ipo_seq":
        return ipo_loss(c, r, rc, rr, beta, chosen_len=None, rejected_len=None)
    if name == "orpo":
        return orpo_loss(c, r, cl, rl, lam=cfg.get("lam", 0.1))
    if name == "simpo":
        return simpo_loss(c, r, cl, rl, beta=cfg.get("beta", 2.0),
                          gamma=cfg.get("gamma", 1.0), normalise=cfg.get("normalise", True))
    if name == "rdpo":
        return rdpo_loss(c, r, rc, rr, beta, cl, rl, alpha=cfg.get("alpha", 0.1))
    if name == "apo_zero":
        return apo_zero_loss(c, r, rc, rr, beta)
    if name == "kto":
        # Flatten the pair into unpaired thumbs-up / thumbs-down, with a mismatched KL.
        pol = torch.cat([c, r])
        ref_lp = torch.cat([rc, rr])
        desirable = torch.cat([torch.ones(c.shape[0], dtype=torch.bool),
                               torch.zeros(r.shape[0], dtype=torch.bool)])
        kl = mismatch_kl(policy, ref, prompts, logs["_chosen_ids"], logs["_rejected_ids"]) if policy is not None else kto_kl(pol, ref_lp)
        return kto_loss(pol, ref_lp, desirable, kl, beta,
                        lambda_d=cfg.get("lambda_d", 1.0), lambda_u=cfg.get("lambda_u", 1.0))
    raise ValueError(f"unknown loss {name}")


def family_step(name, policy, ref, batch, opt, cfg, needs_ref=True):
    prompts, chosen, rejected = pack_pairs(batch, prompt_ids, REPLY_CAP, eos=EOS)
    # ORPO and SimPO do not use a reference, but pair_logps still runs one when given.
    # A frozen copy is cheap at this scale and keeps the log-ratios available for metrics.
    logs = pair_logps(policy, ref, prompts, chosen, rejected, eos=EOS, freeze_ref=True)
    logs["_chosen_ids"] = chosen
    logs["_rejected_ids"] = rejected
    loss, stats = compute_pair_loss(name, logs, cfg, policy=policy if name == "kto" else None,
                                    ref=ref if name == "kto" else None,
                                    prompts=prompts if name == "kto" else None)
    opt.zero_grad()
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    opt.step()
    stats["grad"] = float(grad)
    stats["chosen_len"] = float(logs["chosen_len"].float().mean())
    stats["rejected_len"] = float(logs["rejected_len"].float().mean())
    return stats


def pair_eval(name, policy, ref, rows, cfg, bs=8):
    """Teacher-forced family metrics on a split, no parameter update."""
    policy.eval()
    acc = []
    n = 0
    totals = None
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            batch = rows[i:i + bs]
            prompts, chosen, rejected = pack_pairs(batch, prompt_ids, REPLY_CAP, eos=EOS)
            logs = pair_logps(policy, ref, prompts, chosen, rejected, eos=EOS, freeze_ref=True)
            logs["_chosen_ids"] = chosen
            logs["_rejected_ids"] = rejected
            _, stats = compute_pair_loss(name, logs, cfg, policy=policy if name == "kto" else None,
                                         ref=ref if name == "kto" else None,
                                         prompts=prompts if name == "kto" else None)
            w = len(batch)
            if totals is None:
                totals = {k: 0.0 for k in stats if isinstance(stats[k], (int, float)) and not isinstance(stats[k], bool)}
            for k in totals:
                if k in stats and isinstance(stats[k], (int, float)) and not isinstance(stats[k], bool):
                    totals[k] += stats[k] * w
            n += w
    return {k: totals[k] / max(n, 1) for k in totals}


def format_stats(tag, stats, extra=""):
    bits = [f"{tag}  loss {stats.get('loss', 0):.4f}"]
    if "chosen_reward" in stats:
        bits.append(f"r_c {stats['chosen_reward']:.3f}  r_r {stats.get('rejected_reward', 0):.3f}")
    if "margin" in stats:
        bits.append(f"margin {stats['margin']:.3f}")
    if "accuracy" in stats:
        bits.append(f"acc {stats['accuracy']:.3f}")
    if "chosen_logp" in stats:
        bits.append(f"logp_c {stats['chosen_logp']:.2f}  logp_r {stats.get('rejected_logp', 0):.2f}")
    if "ipo_margin" in stats:
        bits.append(f"ipo_h {stats['ipo_margin']:.3f}  target {stats.get('ipo_target', 0):.3f}")
    if "kl" in stats:
        bits.append(f"kl {stats['kl']:.3f}  v_up {stats.get('value_up', 0):.3f}  v_down {stats.get('value_down', 0):.3f}")
    if "or_term" in stats:
        bits.append(f"sft {stats['sft']:.3f}  or {stats['or_term']:.3f}")
    if "simpo_margin" in stats:
        bits.append(f"simpo_m {stats['simpo_margin']:.3f}")
    if "taxed_margin" in stats:
        bits.append(f"taxed {stats['taxed_margin']:.3f}")
    if extra:
        bits.append(extra)
    return "  ".join(bits)


def unit_checks(log):
    """Algebraic checks on a real SFT batch, including the TRL IPO, APO-zero and KTO arms."""
    torch.manual_seed(0)
    policy = load_wren(SFT_NAME)
    ref = copy_frozen(policy)
    train = clean_pairs("train")
    batch = train[:8]
    prompts, chosen, rejected = pack_pairs(batch, prompt_ids, REPLY_CAP, eos=EOS)
    logs = pair_logps(policy, ref, prompts, chosen, rejected, eos=EOS, freeze_ref=True)
    c, r = logs["chosen_logp"], logs["rejected_logp"]
    rc, rr = logs["ref_chosen"], logs["ref_rejected"]
    cl, rl = logs["chosen_len"], logs["rejected_len"]
    ratios_c, ratios_r = c - rc, r - rr

    # IPO, length-normalised, beta 0.1. At initialisation h = 0 and the loss is (1/(2 beta))^2 = 25.
    loss_ipo, st_ipo = ipo_loss(c, r, rc, rr, 0.1, chosen_len=cl, rejected_len=rl)
    trl_ipo = trl_ipo_loss(ratios_c, ratios_r, cl, rl, 0.1)
    target = 1.0 / (2.0 * 0.1)
    log(f"unit ipo init loss {st_ipo['loss']:.6f}  target_sq {(target ** 2):.6f}  "
        f"h {st_ipo['ipo_margin']:.6e}  target {target:.3f}  "
        f"trl {float(trl_ipo.mean().detach()):.6f}  "
        f"abs_diff {abs(st_ipo['loss'] - float(trl_ipo.mean().detach())):.2e}")

    # IPO at beta 1.0: target is 0.5, init loss is 0.25.
    loss_ipo1, st_ipo1 = ipo_loss(c, r, rc, rr, 1.0, chosen_len=cl, rejected_len=rl)
    log(f"unit ipo_b1 init loss {st_ipo1['loss']:.6f}  target_sq 0.250000  "
        f"h {st_ipo1['ipo_margin']:.6e}  target {st_ipo1['ipo_target']:.3f}")

    # Sequence-level IPO (no length norm), beta 0.1: still (0-5)^2 = 25 at init.
    _, st_ipo_seq = ipo_loss(c, r, rc, rr, 0.1, chosen_len=None, rejected_len=None)
    log(f"unit ipo_seq init loss {st_ipo_seq['loss']:.6f}  h {st_ipo_seq['ipo_margin']:.6e}")

    # KTO at init: r = 0, kl = 0, each side is 1 - sigmoid(0) = 0.5.
    pol = torch.cat([c, r])
    ref_lp = torch.cat([rc, rr])
    desirable = torch.cat([torch.ones(c.shape[0], dtype=torch.bool), torch.zeros(r.shape[0], dtype=torch.bool)])
    kl0 = kto_kl(pol, ref_lp)
    loss_kto, st_kto = kto_loss(pol, ref_lp, desirable, kl0, 0.1)
    trl_c, trl_r = trl_kto_terms(ratios_c, ratios_r, kl0, 0.1)
    trl_kto = float(torch.cat([trl_c, trl_r]).mean().detach())
    log(f"unit kto init loss {st_kto['loss']:.6f}  half 0.500000  kl {st_kto['kl']:.6e}  "
        f"v_up {st_kto['value_up']:.4f}  v_down {st_kto['value_down']:.4f}  "
        f"trl {trl_kto:.6f}  abs_diff {abs(st_kto['loss'] - trl_kto):.2e}")

    # Mismatched KL on this initial batch should also be near 0 (policy equals reference).
    kl_mis = mismatch_kl(policy, ref, prompts, chosen, rejected)
    log(f"unit kto mismatch_kl {float(kl_mis):.6e}")

    # ORPO: SFT term is -mean chosen token logp; odds ratio is defined.
    _, st_orpo = orpo_loss(c, r, cl, rl, lam=0.1)
    log(f"unit orpo init loss {st_orpo['loss']:.6f}  sft {st_orpo['sft']:.4f}  "
        f"or {st_orpo['or_term']:.4f}  log_or {st_orpo['log_odds_ratio']:.4f}  acc {st_orpo['accuracy']:.3f}")

    # SimPO at init is not log 2: there is no reference, and the two mean log-probs already differ.
    _, st_simpo = simpo_loss(c, r, cl, rl, beta=2.0, gamma=1.0, normalise=True)
    log2 = math.log(2.0)
    log(f"unit simpo init loss {st_simpo['loss']:.6f}  log2 {log2:.6f}  "
        f"simpo_m {st_simpo['simpo_margin']:.4f}  acc {st_simpo['accuracy']:.3f}  "
        f"not_log2 {abs(st_simpo['loss'] - log2) > 1e-3}")

    # SimPO without length normalisation: the raw sequence margin is huge.
    _, st_sum = simpo_loss(c, r, cl, rl, beta=2.0, gamma=1.0, normalise=False)
    log(f"unit simpo_sum init loss {st_sum['loss']:.6f}  simpo_m {st_sum['simpo_margin']:.2f}")

    # APO-zero at init: 1 - sigmoid(0) + sigmoid(0) = 1.
    loss_apo, st_apo = apo_zero_loss(c, r, rc, rr, 0.1)
    trl_apo = trl_apo_zero_loss(ratios_c, ratios_r, 0.1)
    log(f"unit apo_zero init loss {st_apo['loss']:.6f}  one 1.000000  "
        f"trl {float(trl_apo.mean().detach()):.6f}  "
        f"abs_diff {abs(st_apo['loss'] - float(trl_apo.mean().detach())):.2e}")

    # R-DPO at init: margin is 0, tax is alpha * (len_w - len_l), loss is -logsigmoid(-tax).
    _, st_rdpo = rdpo_loss(c, r, rc, rr, 0.1, cl, rl, alpha=0.1)
    tax = 0.1 * (cl.float() - rl.float())
    expect = float((-F.logsigmoid(-tax)).mean().detach())
    log(f"unit rdpo init loss {st_rdpo['loss']:.6f}  expect {expect:.6f}  "
        f"taxed {st_rdpo['taxed_margin']:.4f}  mean_len_gap {float((cl - rl).float().mean()):.2f}")

    # After three Adam steps of IPO beta 1.0, the length-normalised margin should move toward 0.5.
    policy2 = load_wren(SFT_NAME)
    for p in policy2.parameters():
        p.requires_grad_(True)
    ref2 = copy_frozen(policy2)
    opt = torch.optim.AdamW(policy2.parameters(), lr=1e-4, weight_decay=0.0)
    cfg = {"beta": 1.0}
    for _ in range(3):
        _ = family_step("ipo", policy2, ref2, batch, opt, cfg)
    prompts, chosen, rejected = pack_pairs(batch, prompt_ids, REPLY_CAP, eos=EOS)
    logs2 = pair_logps(policy2, ref2, prompts, chosen, rejected, eos=EOS, freeze_ref=True)
    _, st_after = ipo_loss(logs2["chosen_logp"], logs2["rejected_logp"], logs2["ref_chosen"],
                           logs2["ref_rejected"], 1.0, logs2["chosen_len"], logs2["rejected_len"])
    log(f"unit ipo after3 loss {st_after['loss']:.6f}  h {st_after['ipo_margin']:.4f}  "
        f"target {st_after['ipo_target']:.3f}  acc {st_after['accuracy']:.3f}")

    return {
        "ipo_init_loss": st_ipo["loss"],
        "ipo_target_sq": target ** 2,
        "ipo_trl_diff": abs(st_ipo["loss"] - float(trl_ipo.mean().detach())),
        "ipo_b1_init_loss": st_ipo1["loss"],
        "kto_init_loss": st_kto["loss"],
        "kto_trl_diff": abs(st_kto["loss"] - trl_kto),
        "kto_mismatch_kl": float(kl_mis),
        "orpo_init_loss": st_orpo["loss"],
        "orpo_sft": st_orpo["sft"],
        "simpo_init_loss": st_simpo["loss"],
        "simpo_not_log2": bool(abs(st_simpo["loss"] - log2) > 1e-3),
        "simpo_sum_init_loss": st_sum["loss"],
        "simpo_sum_margin": st_sum["simpo_margin"],
        "apo_init_loss": st_apo["loss"],
        "apo_trl_diff": abs(st_apo["loss"] - float(trl_apo.mean().detach())),
        "rdpo_init_loss": st_rdpo["loss"],
        "rdpo_expect": expect,
        "ipo_after3_h": st_after["ipo_margin"],
        "ipo_after3_loss": st_after["loss"],
        "mean_len_gap": float((cl - rl).float().mean()),
    }


def train_family(log, name, start_name, train_rows, test_prompts, cfg, ckpt_name,
                 tag=None, eval_every=2, seed=SEED):
    """Fine-tune a copy of `start_name` with a named family loss. The reference is a frozen copy of the start."""
    tag = tag or name
    torch.manual_seed(seed)
    rng = random.Random(seed)
    policy = load_wren(start_name)
    policy.train()
    for p in policy.parameters():
        p.requires_grad_(True)
    ref = copy_frozen(policy)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.get("lr", LR), weight_decay=0.0, betas=(0.9, 0.999))
    rm = load_rm()
    beta = cfg.get("beta", BETA)
    log(f"{tag} cfg name {name}  beta {beta}  lr {cfg.get('lr', LR)}  epochs {cfg.get('epochs', EPOCHS)}  "
        f"batch {cfg.get('batch', BATCH)}  cap {REPLY_CAP}  train {len(train_rows)}  "
        f"test_prompts {len(test_prompts)}  start {start_name}  params {count_params(policy)}  "
        + "  ".join(f"{k} {v}" for k, v in cfg.items() if k not in ("beta", "lr", "epochs", "batch")))
    ev0 = evaluate(policy, rm, test_prompts, log=log, tag=f"{tag} start")
    st0 = pair_eval(name, policy, ref, train_rows, cfg)
    log(format_stats(f"{tag} train-start", st0))
    te0 = pair_eval(name, policy, ref, clean_pairs("test"), cfg)
    log(format_stats(f"{tag} pair-test-start", te0))

    hist = []
    step = 0
    t0 = time.time()
    epochs = cfg.get("epochs", EPOCHS)
    batch = cfg.get("batch", BATCH)
    start_logp_c, start_logp_r = st0.get("chosen_logp", 0.0), st0.get("rejected_logp", 0.0)
    for epoch in range(1, epochs + 1):
        policy.train()
        epoch_stats = []
        for batch_rows in batches(train_rows, batch, rng):
            step += 1
            stats = family_step(name, policy, ref, batch_rows, opt, cfg)
            stats["step"] = step
            stats["epoch"] = epoch
            epoch_stats.append(stats)

        def mean(key):
            vals = [s[key] for s in epoch_stats if key in s and isinstance(s[key], (int, float)) and not isinstance(s[key], bool)]
            return sum(vals) / max(len(vals), 1)

        keys = set()
        for s in epoch_stats:
            keys.update(k for k, v in s.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ("step", "epoch"))
        row = {k: mean(k) for k in keys}
        row["step"] = step
        row["epoch"] = epoch
        extra = f"epoch {epoch}  steps {step}  ({time.time() - t0:.0f}s)"
        log(format_stats(f"{tag} epoch {epoch:02d}", row, extra))
        row["d_logp_c"] = row.get("chosen_logp", 0) - start_logp_c
        row["d_logp_r"] = row.get("rejected_logp", 0) - start_logp_r
        if epoch % eval_every == 0 or epoch == epochs:
            ev = evaluate(policy, rm, test_prompts, log=log, tag=f"{tag} test epoch {epoch}")
            row["test_rm"] = ev["rm_mean"]
            row["test_len"] = ev["len_mean"]
            row["test_stopped"] = ev["stopped"]
            row["test_words"] = ev["words_mean"]
            row["test_repeat"] = ev["repeat_mean"]
            te = pair_eval(name, policy, ref, clean_pairs("test"), cfg)
            log(format_stats(f"{tag} pair-test epoch {epoch}", te))
            row["pair_test"] = te
        hist.append(row)

    ev_end = evaluate(policy, rm, test_prompts, log=log, tag=f"{tag} test")
    st_end = pair_eval(name, policy, ref, train_rows, cfg)
    log(format_stats(f"{tag} train-end", st_end))
    te_end = pair_eval(name, policy, ref, clean_pairs("test"), cfg)
    log(format_stats(f"{tag} pair-test-end", te_end))
    log(f"{tag} d_logp_c {st_end.get('chosen_logp', 0) - start_logp_c:+.3f}  "
        f"d_logp_r {st_end.get('rejected_logp', 0) - start_logp_r:+.3f}  "
        f"start_logp_c {start_logp_c:.3f}  start_logp_r {start_logp_r:.3f}")
    sample_row = next((r for r in test_prompts if r["prompt_id"] == "trazodone-fireworks"), test_prompts[0])
    from gen import generate_replies
    replies, _, _ = generate_replies(policy, [sample_row["message"]], temperature=0.0)
    log(f"{tag} sample {sample_row['prompt_id']}: {replies[0]!r}")
    nparams = count_params(policy)
    save_wren(policy, ckpt_name, extra={"loss": name, "train_cfg": cfg, "start": start_name})
    log(f"{tag} wrote {ckpt_name}.pt  ({time.time() - t0:.0f}s)")
    # Free the models before the next run.
    del policy, ref, opt, rm
    return {
        "cfg": {"name": name, **cfg, "start": start_name, "params": nparams},
        "hist": hist,
        "start_eval": slim(ev0, test_prompts),
        "end_eval": slim(ev_end, test_prompts),
        "start_train": st0,
        "end_train": st_end,
        "start_test_pairs": te0,
        "end_test_pairs": te_end,
        "sample": {"prompt_id": sample_row["prompt_id"], "reply": replies[0]},
        "seconds": time.time() - t0,
    }


# Default bakeoff. DPO is the Chapter 28 checkpoint, re-scored in report/judge, not retrained.
BAKEOFF = [
    {"key": "ipo", "name": "ipo", "ckpt": IPO_NAME, "cfg": {"beta": 0.1, "epochs": EPOCHS}},
    {"key": "ipo_b1", "name": "ipo", "ckpt": "wren_ch29_ipo_b1", "cfg": {"beta": 1.0, "epochs": EPOCHS}, "tag": "ipo_b1"},
    {"key": "kto", "name": "kto", "ckpt": KTO_NAME, "cfg": {"beta": 0.1, "lambda_d": 1.0, "lambda_u": 1.0, "epochs": EPOCHS}},
    {"key": "orpo", "name": "orpo", "ckpt": ORPO_NAME, "cfg": {"lam": 0.1, "epochs": EPOCHS}},
    {"key": "simpo", "name": "simpo", "ckpt": SIMPO_NAME, "cfg": {"beta": 2.0, "gamma": 1.0, "normalise": True, "epochs": EPOCHS}},
    {"key": "rdpo", "name": "rdpo", "ckpt": RDPO_NAME, "cfg": {"beta": 0.1, "alpha": 0.1, "epochs": EPOCHS}},
    {"key": "apo_zero", "name": "apo_zero", "ckpt": APO_NAME, "cfg": {"beta": 0.1, "epochs": EPOCHS}},
]


def main():
    def run_units(log):
        return unit_checks(log)
    cached("units", run_units)

    train = clean_pairs("train")
    test = unique_prompts("test")

    def announce(log):
        log(f"clean-train {len(train)}  clean-test-pairs {len(clean_pairs('test'))}  "
            f"unique test prompts {len(test)}  unique train prompts {len(unique_prompts('train'))}")
        return {"train": len(train), "test_pairs": len(clean_pairs("test")), "test_prompts": len(test)}
    cached("data", announce)

    for spec in BAKEOFF:
        def run(log, spec=spec):
            return train_family(log, spec["name"], SFT_NAME, train, test, spec["cfg"],
                                spec["ckpt"], tag=spec.get("tag", spec["key"]), eval_every=2, seed=SEED)
        cached(spec["key"], run, ckpt=spec["ckpt"])


if __name__ == "__main__":
    main()
