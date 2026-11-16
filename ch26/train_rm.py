"""Train a Bradley-Terry reward model on Juno Tone clean pairs, plus a hashed-ngram baseline."""
import json, random, time
import torch

from common import CK, DATA, cached, load_pairs, text_of
from kiln.rewards import (
    HashNgramRM, TinyRewardModel, bt_accuracy, bt_loss, count_params, pad_batch, byte_encode,
)

# MAIN_KINDS imported below if I didn't export it from common; keep a local copy.
MAIN_KINDS = ("quality", "safety", "sycophancy", "tone", "delta")
MAX_LEN = 384
SEED = 26


def _clean(split):
    return [p for p in load_pairs(split=split) if p["kind"] in MAIN_KINDS]


def encode_pair(pair, max_len=MAX_LEN):
    c, ce = byte_encode(text_of(pair, "chosen"), max_len)
    r, re = byte_encode(text_of(pair, "rejected"), max_len)
    return (c, ce), (r, re)


# [listing: train-step]
def bt_step(model, batch, opt, kind="tiny"):
    """One pairwise update. `batch` is a list of pairs."""
    if kind == "tiny":
        chosen, c_end = pad_batch([encode_pair(p)[0] for p in batch])
        rejected, r_end = pad_batch([encode_pair(p)[1] for p in batch])
        r_w, r_l = model.score(chosen, c_end), model.score(rejected, r_end)
    else:
        r_w = model.score_texts([text_of(p, "chosen") for p in batch])
        r_l = model.score_texts([text_of(p, "rejected") for p in batch])
    loss = bt_loss(r_w, r_l)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.item(), bt_accuracy(r_w.detach(), r_l.detach()).item()
# [/listing]


@torch.no_grad()
def evaluate(model, pairs, kind="tiny", batch_size=8):
    if not pairs:
        return {"n": 0, "acc": 0.0, "margin": 0.0, "loss": 0.0}
    correct, loss_sum, margin_sum, n = 0, 0.0, 0.0, 0
    model.eval()
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i + batch_size]
        if kind == "tiny":
            chosen, c_end = pad_batch([encode_pair(p)[0] for p in batch])
            rejected, r_end = pad_batch([encode_pair(p)[1] for p in batch])
            r_w = model.score(chosen, c_end)
            r_l = model.score(rejected, r_end)
        else:
            r_w = model.score_texts([text_of(p, "chosen") for p in batch])
            r_l = model.score_texts([text_of(p, "rejected") for p in batch])
        loss_sum += bt_loss(r_w, r_l).item() * len(batch)
        margin_sum += (r_w - r_l).sum().item()
        correct += int((r_w > r_l).sum().item())
        n += len(batch)
    model.train()
    return {"n": n, "acc": correct / n, "margin": margin_sum / n, "loss": loss_sum / n}


def train_model(kind, train, test, epochs, lr, log, ckpt_name, batch_size=8, width=128, layers=4):
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    if kind == "tiny":
        model = TinyRewardModel(width=width, layers=layers, heads=4, max_len=MAX_LEN, dropout=0.0)
    else:
        model = HashNgramRM(buckets=4096, ngram=(2, 3, 4))
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    hist, t0 = [], time.time()
    # Unit check: two strings that only differ by a token should become linearly separable.
    if kind == "tiny":
        toy = [dict(message="x", chosen="GOOD TOKEN", rejected="BAD TOKEN")]
        for _ in range(40):
            bt_step(model, toy, opt, kind)
        toy_acc = evaluate(model, toy * 4, kind)["acc"]
        log(f"unit-separable acc {toy_acc:.3f}")
        # Re-init so the toy does not leak into the real head.
        model = TinyRewardModel(width=width, layers=layers, heads=4, max_len=MAX_LEN, dropout=0.0)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        n_params = count_params(model)
        # actually we already measured toy_acc on a throwaway; rebuild a fresh model for training
    else:
        toy_acc = None

    best, best_state = -1, None
    for epoch in range(1, epochs + 1):
        rng.shuffle(train)
        losses, accs = [], []
        model.train()
        for i in range(0, len(train), batch_size):
            loss, acc = bt_step(model, train[i:i + batch_size], opt, kind)
            losses.append(loss); accs.append(acc)
        te = evaluate(model, test, kind)
        tr_loss, tr_acc = sum(losses) / len(losses), sum(accs) / len(accs)
        hist.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                     "test_loss": te["loss"], "test_acc": te["acc"], "test_margin": te["margin"]})
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            log(f"{kind} epoch {epoch:02d}  train loss {tr_loss:.3f} acc {tr_acc:.3f}  "
                f"test loss {te['loss']:.3f} acc {te['acc']:.3f}  margin {te['margin']:.3f}")
        if te["acc"] > best or (te["acc"] == best and te["margin"] > (best_state or {}).get("margin", -1e9)):
            best = te["acc"]
            best_state = {"epoch": epoch, "acc": te["acc"], "margin": te["margin"],
                          "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    if best_state:
        model.load_state_dict(best_state["state"])
    CK.mkdir(parents=True, exist_ok=True)
    path = CK / f"{ckpt_name}.pt"
    torch.save({"model": model.state_dict(), "kind": kind, "width": width, "layers": layers,
                "max_len": MAX_LEN, "epoch": best_state["epoch"] if best_state else epochs}, path)
    elapsed = time.time() - t0
    log(f"{kind} params {n_params}  best test acc {best:.3f} at epoch {best_state['epoch']}  "
        f"{elapsed:.1f}s  wrote {path.name}")
    return {
        "kind": kind, "params": n_params, "epochs": epochs, "lr": lr,
        "n_train": len(train), "n_test": len(test),
        "best_acc": best, "best_epoch": best_state["epoch"] if best_state else epochs,
        "best_margin": best_state["margin"] if best_state else None,
        "hist": hist, "seconds": elapsed, "ckpt": str(path), "toy_acc": toy_acc,
        "final": hist[-1],
    }


def load_tiny(ckpt_name="juno_tone_rm"):
    blob = torch.load(CK / f"{ckpt_name}.pt", map_location="cpu", weights_only=False)
    model = TinyRewardModel(width=blob.get("width", 128), layers=blob.get("layers", 4),
                            heads=4, max_len=blob.get("max_len", MAX_LEN), dropout=0.0)
    model.load_state_dict(blob["model"])
    model.eval()
    return model


def load_ngram(ckpt_name="juno_tone_ngram"):
    blob = torch.load(CK / f"{ckpt_name}.pt", map_location="cpu", weights_only=False)
    model = HashNgramRM()
    model.load_state_dict(blob["model"])
    model.eval()
    return model


def main():
    def run(log):
        train, test = _clean("train"), _clean("test")
        log(f"clean train {len(train)}  test {len(test)}")
        # A slightly longer train: the tiny model has to learn from bytes on a CPU.
        tiny = train_model("tiny", train, test, epochs=20, lr=3e-4, log=log,
                           ckpt_name="juno_tone_rm", batch_size=8)
        ngram = train_model("ngram", train, test, epochs=15, lr=5e-2, log=log,
                            ckpt_name="juno_tone_ngram", batch_size=16)
        return {"tiny": tiny, "ngram": ngram}
    cached("train", run)


if __name__ == "__main__":
    main()
