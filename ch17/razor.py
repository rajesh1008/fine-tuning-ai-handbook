"""SFT against an on-policy method, starting from the same short Scribe seed, for RL's Razor."""
from common import *

SEED_STEPS, REST = 16, 44
GEN_MAX, TEMP, GROUP = 48, 0.8, 2


def save_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def load_cpu(model, sd):
    model.load_state_dict({k: v.to(next(model.parameters()).device) for k, v in sd.items()})
    return model


def field_reward(text, gold):
    g = scribe.grade(text, gold)
    return (0.2 * int(g["format"]) + 0.2 * sum(int(g[f]) for f in scribe.FIELDS))


# [listing: reinforce]
def reinforce_loss(model, ids, mask, adv, attn):
    """Token-mean REINFORCE: -advantage times the log-probability of the sampled completion."""
    logits = model(ids, attention_mask=attn).logits
    logp = torch.nn.functional.log_softmax(logits[:, :-1], dim=-1)
    tok_lp = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    cm = mask[:, 1:].float()
    seq = (tok_lp * cm).sum(-1) / cm.sum(-1).clamp(min=1)
    return -(adv * seq).mean(), float(seq.detach().mean())
# [/listing]


def sample_batch(model, tok, examples, group=GROUP, max_new=GEN_MAX, temp=TEMP):
    """Draw `group` completions per example and score them against the gold record."""
    model.eval()
    convs = [scribe.messages(e, False) for e in examples for _ in range(group)]
    golds = [e["record"] for e in examples for _ in range(group)]
    tok.padding_side = "left"
    texts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in convs]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=True,
                             temperature=temp, pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id)
    plen = enc["input_ids"].shape[1]
    rows = []
    for i, g in enumerate(golds):
        full = gen[i]
        # reconstruct prompt ids from the unpadded right-aligned encode
        prompt = enc["input_ids"][i]
        # generated part
        new = full[plen:]
        # drop pad
        new = new[new != tok.pad_token_id]
        text = tok.decode(new, skip_special_tokens=True)
        r = field_reward(text, g)
        # ids for the loss: unpadded prompt (no left pad) + completion
        p_ids = tok(texts[i], add_special_tokens=False)["input_ids"]
        c_ids = new.tolist()
        if not c_ids:
            c_ids = [tok.eos_token_id]
        rows.append({"ids": p_ids + c_ids, "mask": [0] * len(p_ids) + [1] * len(c_ids),
                     "reward": r, "text": text})
    return rows


def on_policy_train(model, tok, log, steps, lr=LR):
    """GROUP samples per prompt, REINFORCE with a batch-mean baseline, cosine schedule."""
    opt = hp.make_optim(model, "adamw", lr, 0.0)
    hist, t0 = [], __import__("time").time()
    idx = 0
    for step in range(steps):
        hp.apply_lr(opt, hp.lr_at(step, steps, lr, min(WARM, steps), "cosine"))
        start = idx
        batch_ex = [TRAIN[(start + i) % len(TRAIN)] for i in range(MB)]
        idx = start + MB
        rows = sample_batch(model, tok, batch_ex)
        rewards = torch.tensor([r["reward"] for r in rows], dtype=torch.float32)
        adv = rewards - rewards.mean()
        # pad
        L = max(len(r["ids"]) for r in rows)
        ids, mask = [], []
        for r in rows:
            n = L - len(r["ids"])
            ids.append(r["ids"] + [tok.pad_token_id] * n)
            mask.append(r["mask"] + [0] * n)
        ids = torch.tensor(ids)
        mask = torch.tensor(mask)
        attn = torch.zeros_like(ids)
        for i, r in enumerate(rows):
            attn[i, :len(r["ids"])] = 1
        model.train()
        opt.zero_grad(set_to_none=True)
        loss, mean_lp = reinforce_loss(model, ids, mask, adv, attn)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        rec = {"step": step + 1, "loss": float(loss.detach()), "reward": float(rewards.mean()),
               "lr": opt.param_groups[0]["lr"], "logp": mean_lp}
        if (step + 1) % 8 == 0 or step == 0 or step + 1 == steps:
            hist.append(rec)
            log(f"  step {step+1:3d}  reward {rec['reward']:.3f}  loss {rec['loss']:.3f}  "
                f"logp {rec['logp']:.3f}")
    return model, hist, __import__("time").time() - t0


print("== seed16 ==")

def seed16(log):
    """Short gold SFT used as the common starting point for both continuations."""
    return train_and_measure(log, lr=LR, steps=SEED_STEPS, snapshots=())

cached("seed16", seed16)

print("== sft-rest ==")

def sft_rest(log):
    """Continue gold SFT from the seed for REST further steps."""
    model, tok, frozen = clone_base()
    # Retrain the seed (cheap, 16 steps) so we do not have to serialise a 56 MB checkpoint.
    ds = sft.dataset(tok, [scribe.messages(e) for e in TRAIN[:512]])
    model, hist1, secs1, opt = hp.train(
        model, tok, ds, lambda s: None, steps=SEED_STEPS, mb=MB, accum=ACCUM,
        lr=LR, warmup=WARM, sched="cosine", seed=0)
    points = []

    def hook(step, rec, model_):
        if step in (16, 28, 44):
            log(f"  -- snapshot at continued step {step} (total {SEED_STEPS + step}) --")
            points.append({"step": SEED_STEPS + step, "loss": rec["loss"],
                           **measure(model_, tok, frozen, log, 64, tag="  ")})
            model_.train()
        return False

    model, hist, secs, opt = hp.train(
        model, tok, ds, log, steps=REST, mb=MB, accum=ACCUM, lr=LR, warmup=0,
        sched="cosine", seed=1, on_step=hook)
    log(f"continued {hist[-1]['step']} steps  {secs:.0f}s")
    log("loss " + " ".join(f"{h['step']}:{h['loss']:.3f}" for h in hist))
    final = measure(model, tok, frozen, log, 64, tag="")
    log("sample: " + repr(final["samples"][0][:160]))
    return {"score": final["score"], "battery": final["battery"], "forget": final["forget"],
            "kl_scribe": final["kl_scribe"], "kl_general": final["kl_general"],
            "groups": final["groups"], "energy": final["energy"],
            "hist": hist, "secs": round(secs + secs1), "points": points,
            "samples": final["samples"], "bleed_sample": final["bleed_sample"]}

cached("sft_rest", sft_rest)

print("== onpolicy-rest ==")

def onpolicy_rest(log):
    """Continue from the same seed with on-policy REINFORCE for REST steps."""
    model, tok, frozen = clone_base()
    ds = sft.dataset(tok, [scribe.messages(e) for e in TRAIN[:512]])
    model, hist1, secs1, opt = hp.train(
        model, tok, ds, lambda s: None, steps=SEED_STEPS, mb=MB, accum=ACCUM,
        lr=LR, warmup=WARM, sched="cosine", seed=0)
    log(f"seed restored in {secs1:.0f}s, starting on-policy for {REST} steps")
    model, hist, secs = on_policy_train(model, tok, log, REST, lr=LR)
    log(f"on-policy {hist[-1]['step']} steps  {secs:.0f}s")
    log("reward " + " ".join(f"{h['step']}:{h['reward']:.3f}" for h in hist))
    final = measure(model, tok, frozen, log, 64, tag="")
    log("sample: " + repr(final["samples"][0][:160]))
    return {"score": final["score"], "battery": final["battery"], "forget": final["forget"],
            "kl_scribe": final["kl_scribe"], "kl_general": final["kl_general"],
            "groups": final["groups"], "energy": final["energy"],
            "hist": hist, "secs": round(secs + secs1),
            "samples": final["samples"], "bleed_sample": final["bleed_sample"]}

cached("onpolicy_rest", onpolicy_rest)


print("== onpolicy-rft ==")

# [listing: rft]
def collect_on_policy(model, tok, examples):
    """Keep greedy seed completions that already have a valid four-line format."""
    convs, kept = [], 0
    outs = sft.generate(model, tok, [scribe.messages(e, False) for e in examples])
    for (text, _, _), e in zip(outs, examples):
        if scribe.grade(text, e["record"])["format"]:
            convs.append(scribe.messages(e, False) + [{"role": "assistant", "content": text}])
            kept += 1
    return convs, kept
# [/listing]


def onpolicy_rft(log):
    """Continue from the same seed by SFT on the seed model's own valid records."""
    model, tok, frozen = clone_base()
    ds = sft.dataset(tok, [scribe.messages(e) for e in TRAIN[:512]])
    model, hist1, secs1, opt = hp.train(
        model, tok, ds, lambda s: None, steps=SEED_STEPS, mb=MB, accum=ACCUM,
        lr=LR, warmup=WARM, sched="cosine", seed=0)
    convs, kept = collect_on_policy(model, tok, TRAIN[:256])
    log(f"seed restored in {secs1:.0f}s, kept {kept}/256 format-valid on-policy records")
    ds2 = sft.dataset(tok, convs)
    model, hist, secs, opt = hp.train(
        model, tok, ds2, log, steps=REST, mb=MB, accum=ACCUM, lr=LR, warmup=0,
        sched="cosine", seed=1)
    log(f"rft {hist[-1]['step']} steps  {secs:.0f}s")
    log("loss " + " ".join(f"{h['step']}:{h['loss']:.3f}" for h in hist))
    final = measure(model, tok, frozen, log, 64, tag="")
    log("sample: " + repr(final["samples"][0][:160]))
    return {"score": final["score"], "battery": final["battery"], "forget": final["forget"],
            "kl_scribe": final["kl_scribe"], "kl_general": final["kl_general"],
            "groups": final["groups"], "energy": final["energy"],
            "hist": hist, "secs": round(secs + secs1), "kept": kept,
            "samples": final["samples"], "bleed_sample": final["bleed_sample"]}

cached("onpolicy_rft", onpolicy_rft)
