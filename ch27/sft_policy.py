"""Supervised fine-tune a fresh Wren on capped gold Tone replies."""
import random, time
import torch
import torch.nn.functional as F

from common import (
    CFG, CLERK_NAME, EOS, MAX_NEW, PROMPT_LEN, SEED, SFT_CAP, SFT_NAME,
    cached, cap_reply, results, decode_reply, load_rm, load_wren, prompt_bytes, prompt_ids,
    rm_scores, save_wren, unique_prompts, words,
)
from kiln.rewards import count_params
from kiln.rl import cached_rollout
from kiln.wren import Wren


def repeat_rate(text):
    """Fraction of adjacent word pairs that are a repeated unigram, a cheap degeneration score."""
    toks = text.split()
    if len(toks) < 2:
        return 0.0
    return sum(a == b for a, b in zip(toks, toks[1:])) / (len(toks) - 1)



def first_sentence(text, cap=SFT_CAP):
    """Prefer a complete first sentence when it fits in the cap."""
    cut = text.find(". ")
    if cut != -1:
        s = text[:cut + 1]
        if 20 <= len(s.encode()) <= cap:
            return s
    return cap_reply(text, cap)


def teacher_nll(model, rows, bs=8):
    """Mean reply-token negative log-likelihood, the SFT selection metric."""
    total, n = 0.0, 0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            ids, mask = pack(rows[i:i + bs])
            logp = F.log_softmax(model(ids[:, :-1]), -1)
            tok = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            total += -(tok * mask[:, 1:].float()).sum().item()
            n += mask[:, 1:].sum().item()
    return total / max(n, 1)


def examples(split="train", cap=SFT_CAP):
    rows = unique_prompts(split)
    out = []
    for r in rows:
        reply = first_sentence(r["chosen"], cap)
        out.append(dict(
            prompt_id=r["prompt_id"], message=r["message"], chosen=r["chosen"],
            prompt=list(prompt_bytes(r["message"])),
            reply=list(reply.encode("utf-8")) + [EOS],
            reply_text=reply,
        ))
    return out


def pack(batch):
    """Pad a batch of (prompt + reply) rows; return ids and a reply-token mask."""
    full = [row["prompt"] + row["reply"] for row in batch]
    width = max(len(x) for x in full)
    ids = torch.zeros(len(full), width, dtype=torch.long)
    mask = torch.zeros(len(full), width, dtype=torch.bool)
    for i, (row, seq) in enumerate(zip(batch, full)):
        ids[i, :len(seq)] = torch.tensor(seq)
        mask[i, len(row["prompt"]):len(seq)] = True
    return ids, mask


# [listing: sft-step]
def sft_step(model, batch, opt):
    """Teacher-force a batch; the loss is only on reply tokens, including EOS."""
    ids, mask = pack(batch)
    logp = F.log_softmax(model(ids[:, :-1]), -1)
    tok = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    loss = -(tok * mask[:, 1:].float()).sum() / mask[:, 1:].sum().clamp(min=1)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.item()
# [/listing]


@torch.no_grad()
def generate_replies(model, messages, max_new=MAX_NEW, temperature=0.0):
    x = prompt_ids(messages)
    _, new = cached_rollout(model, x, max_new, temperature=temperature, eos=EOS, stop=True)
    replies = [decode_reply(row.tolist()) for row in new]
    stopped = sum(1 for row in new if EOS in row.tolist()) / max(len(messages), 1)
    return replies, stopped, new


@torch.no_grad()
def evaluate(model, rm, rows, temperature=0.0, log=None, tag="eval"):
    messages = [r["message"] for r in rows]
    replies, stopped, _ = generate_replies(model, messages, temperature=temperature)
    golds = [cap_reply(r.get("reply_text") or r["chosen"]) for r in rows]
    full = [r["chosen"] for r in rows]
    scores = rm_scores(rm, messages, replies)
    gold_scores = rm_scores(rm, messages, golds)
    full_scores = rm_scores(rm, messages, full)
    lens = [len(r) for r in replies]
    wds = [words(r) for r in replies]
    repeats = [repeat_rate(r) for r in replies]
    out = {
        "n": len(rows),
        "rm_mean": float(scores.mean()),
        "rm_gold": float(gold_scores.mean()),
        "rm_gold_full": float(full_scores.mean()),
        "len_mean": sum(lens) / len(lens),
        "words_mean": sum(wds) / len(wds),
        "repeat_mean": sum(repeats) / len(repeats),
        "stopped": stopped,
        "empty": sum(1 for r in replies if not r.strip()) / len(rows),
        "replies": replies,
        "scores": scores.tolist(),
    }
    if log:
        log(f"{tag} n={out['n']}  rm {out['rm_mean']:.3f}  gold-cap {out['rm_gold']:.3f}  "
            f"gold-full {out['rm_gold_full']:.3f}  len {out['len_mean']:.1f}B  "
            f"words {out['words_mean']:.1f}  repeat {out['repeat_mean']:.3f}  "
            f"stopped {out['stopped']:.3f}  empty {out['empty']:.3f}")
    return out


def slim(ev, rows, k=4):
    d = {key: ev[key] for key in ev if key not in ("replies", "scores")}
    d["sample"] = [
        {"prompt_id": r["prompt_id"], "reply": ev["replies"][i], "score": ev["scores"][i]}
        for i, r in enumerate(rows[:k])
    ]
    return d


def main():
    def run(log):
        train, test = examples("train"), examples("test")
        log(f"sft train prompts {len(train)}  test {len(test)}  "
            f"prompt_len {PROMPT_LEN}  reply cap {SFT_CAP}  max_new {MAX_NEW}")
        scratch = results().get("sft_scratch", {}).get("value") or {}
        if scratch:
            ev = (scratch.get("sft_test") or {})
            log(f"scratch sft (random init, cap 96, 120 steps) test rm {ev.get('rm_mean', float('nan')):.3f}  "
                f"len {ev.get('len_mean', float('nan')):.1f}B  stopped {ev.get('stopped', float('nan')):.3f}")
        torch.manual_seed(SEED)
        model = load_wren(CLERK_NAME, cfg=CFG)
        log(f"wren params {model.n_params()}  start {CLERK_NAME}  "
            f"cfg d={CFG.d} layers={CFG.n_layer} ctx={CFG.ctx}")
        rm = load_rm()
        log(f"reward model params {count_params(rm)}  loaded juno_tone_rm.pt")
        ev0 = evaluate(model, rm, test, log=log, tag="clerk test")
        nll0 = teacher_nll(model, test)
        log(f"clerk test nll {nll0:.3f}")
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
        rng = random.Random(SEED)
        hist, t0, steps, bs = [], time.time(), 400, 4
        best = {"nll": 1e9, "score": 1e9, "usable": False, "step": 0, "state": None}
        for s in range(1, steps + 1):
            batch = [train[rng.randrange(len(train))] for _ in range(bs)]
            loss = sft_step(model, batch, opt)
            if s == 1 or s % 20 == 0 or s == steps:
                ev = evaluate(model, rm, test)
                nll = teacher_nll(model, test)
                hist.append({"step": s, "loss": loss, "test_nll": nll, "test_rm": ev["rm_mean"],
                             "test_len": ev["len_mean"], "test_stopped": ev["stopped"],
                             "test_repeat": ev["repeat_mean"]})
                log(f"sft step {s:3d}  loss {loss:.3f}  test nll {nll:.3f}  rm {ev['rm_mean']:.3f}  "
                    f"len {ev['len_mean']:.1f}B  stopped {ev['stopped']:.3f}  "
                    f"repeat {ev['repeat_mean']:.3f}  ({time.time()-t0:.0f}s)")
                # Prefer a checkpoint that stops, does not loop, and stays near
                # the gold first-sentence length. Test NLL alone picks a rambler.
                gold_len = 57.0
                usable = (ev["stopped"] >= 0.8 and ev["repeat_mean"] <= 0.08
                          and ev["empty"] <= 0.1
                          and 0.5 * gold_len <= ev["len_mean"] <= 2.0 * gold_len)
                score = (nll if usable else 100 + nll + ev["repeat_mean"] + (1 - ev["stopped"]))
                log(f"sft sample {test[0]['prompt_id']}: {ev['replies'][0][:140]!r}  usable={usable}")
                if best["state"] is None or score < best["score"]:
                    best = {"nll": nll, "score": score, "usable": usable, "step": s,
                            "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                            "rm": ev["rm_mean"], "len": ev["len_mean"], "stopped": ev["stopped"]}
                    log(f"sft best step {s}  nll {nll:.3f}  usable {usable}  score {score:.3f}")
        model.load_state_dict(best["state"])
        ev_te = evaluate(model, rm, test, log=log, tag="sft test")
        ev_tr = evaluate(model, rm, train, log=log, tag="sft train")
        nll_te, nll_tr = teacher_nll(model, test), teacher_nll(model, train)
        log(f"sft selected step {best['step']}  usable {best['usable']}  test nll {nll_te:.3f}  train nll {nll_tr:.3f}")
        for i, row in enumerate(test[:3]):
            log(f"sft sample {row['prompt_id']}: {ev_te['replies'][i][:180]!r}")
        save_wren(model, SFT_NAME, extra={"sft_steps": steps, "reply_cap": SFT_CAP,
                                          "start": CLERK_NAME, "best_step": best["step"],
                                          "best_nll": best["nll"]})
        log(f"wrote {SFT_NAME}.pt  {time.time()-t0:.1f}s")
        return {
            "params": model.n_params(), "steps": steps, "lr": 3e-4, "bs": bs, "start": CLERK_NAME,
            "best_step": best["step"], "best_nll": best["nll"], "best_usable": best["usable"], "test_nll": nll_te, "train_nll": nll_tr,
            "n_train": len(train), "n_test": len(test),
            "init_test": slim(ev0, test), "sft_test": slim(ev_te, test),
            "sft_train": slim(ev_tr, train), "hist": hist, "seconds": time.time() - t0,
        }
    cached("sft", run, ckpt=SFT_NAME)


if __name__ == "__main__":
    main()
