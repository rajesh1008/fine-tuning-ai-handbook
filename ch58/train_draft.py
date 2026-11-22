"""Train a 2-layer Scribe draft so speculative decoding has a real acceptance rate."""
import random
import time
import torch
from kiln import scribe
from ch58.common import *
from serve.scratch_server.spec import make_layer_draft

DRAFT_PATH = ART / "draft_2l.pt"
STEPS = 150
BATCH = 4
LR = 3e-4
SEED = 0


def _ids(tok, row):
    msgs = scribe.messages(row, True)
    text = tok.apply_chat_template(msgs, add_generation_prompt=False, tokenize=False)
    ids = tok(text, add_special_tokens=False).input_ids
    p_msgs = scribe.messages(row, False)
    ptext = tok.apply_chat_template(p_msgs, add_generation_prompt=True, tokenize=False)
    plen = len(tok(ptext, add_special_tokens=False).input_ids)
    return ids, plen


def batch_loss(draft, tok, rows):
    recs = [_ids(tok, r) for r in rows]
    mlen = max(len(ids) for ids, _ in recs)
    pad = tok.eos_token_id or 0
    x = torch.full((len(recs), mlen), pad, dtype=torch.long)
    attn = torch.zeros(len(recs), mlen, dtype=torch.long)
    labels = torch.full((len(recs), mlen), -100, dtype=torch.long)
    for i, (ids, pl) in enumerate(recs):
        n = len(ids)
        x[i, :n] = torch.tensor(ids)
        attn[i, :n] = 1
        labels[i, pl:n] = torch.tensor(ids[pl:n])
    return draft(input_ids=x, attention_mask=attn, labels=labels).loss


def train(model, tok, log):
    random.seed(SEED)
    torch.manual_seed(SEED)
    draft = make_layer_draft(model, DRAFT_LAYERS)
    for p in draft.parameters():
        p.requires_grad_(True)
    draft.train()
    opt = torch.optim.AdamW(draft.parameters(), lr=LR)
    rows, _ = scribe.splits()
    losses = []
    t0 = time.perf_counter()
    for step in range(STEPS):
        opt.zero_grad()
        loss = batch_loss(draft, tok, random.sample(list(rows), BATCH))
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if step % 25 == 0 or step == STEPS - 1:
            log(f"step {step} loss {losses[-1]:.4f} elapsed_s {time.perf_counter()-t0:.1f}")
    draft.eval()
    for p in draft.parameters():
        p.requires_grad_(False)
    torch.save({"state_dict": draft.state_dict(), "n_layers": DRAFT_LAYERS,
                "steps": STEPS, "seed": SEED, "final_loss": losses[-1]}, DRAFT_PATH)
    n_params = sum(p.numel() for p in draft.parameters())
    log(f"saved {DRAFT_PATH} params {n_params} final_loss {losses[-1]:.4f} "
        f"bytes {DRAFT_PATH.stat().st_size}")
    return {
        "path": str(DRAFT_PATH),
        "params": n_params,
        "steps": STEPS,
        "batch": BATCH,
        "lr": LR,
        "seed": SEED,
        "final_loss": losses[-1],
        "loss_0": losses[0],
        "loss_25": losses[25] if len(losses) > 25 else None,
        "bytes": DRAFT_PATH.stat().st_size,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def load_trained_draft(model):
    rec = torch.load(DRAFT_PATH, map_location="cpu", weights_only=False)
    draft = make_layer_draft(model, rec.get("n_layers", DRAFT_LAYERS))
    draft.load_state_dict(rec["state_dict"])
    draft.eval()
    for p in draft.parameters():
        p.requires_grad_(False)
    return draft


def main():
    def run(log):
        if DRAFT_PATH.exists() and "train-draft" in results():
            # still print, cached() handles replay; this branch is unused
            pass
        model, tok = load_merged_scribe()
        out = train(model, tok, log)
        drop(model)
        return out
    cached("train-draft", run)


if __name__ == "__main__":
    main()
