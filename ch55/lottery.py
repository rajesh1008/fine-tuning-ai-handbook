"""55.4: a lottery-ticket experiment on Wren, the same 90k-parameter bird as Chapters 53–54."""
import copy, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import common as C
from kiln import scribe
from kiln.wren import Wren, WrenConfig, encode, train as wren_train, evaluate as wren_eval, batches
from kiln.prune.methods import prune_per_row, magnitude_scores


def corpus():
    train, test = scribe.splits()
    tr = "\n".join(e["record"] + "\n" + e["dictation"] for e in train)
    te = "\n".join(e["record"] + "\n" + e["dictation"] for e in test)
    return tr, te


def apply_masks(model, masks):
    for name, mod in model.named_modules():
        if name in masks:
            mod.weight.data.mul_(masks[name].to(mod.weight.device))


def make_masks(model, sparsity, shuffled=False, seed=0):
    masks = {}
    g = torch.Generator().manual_seed(seed)
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        W = mod.weight.detach()
        if shuffled:
            scores = torch.rand(W.shape, generator=g)
        else:
            scores = magnitude_scores(W)
        rec, _ = prune_per_row(W, scores, sparsity, invert=False)
        masks[name] = (rec != 0).to(W.dtype)
    return masks


def train_masked(model, ids, masks, steps=300, bs=32, lr=3e-3, seed=0, log_every=50,
                 val_ids=None, log=print, label="ticket"):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    warm = max(1, steps // 20)
    hist = []
    t0 = time.time()
    apply_masks(model, masks)
    for s in range(1, steps + 1):
        f = s / warm if s <= warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1)))
        for gr in opt.param_groups:
            gr["lr"] = lr * f
        x, y = batches(ids, model.c.ctx, bs, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        apply_masks(model, masks)
        if s % log_every == 0 or s == steps:
            vl = wren_eval(model, val_ids) if val_ids is not None else float("nan")
            hist.append((s, loss.item(), vl))
            log(f"{label} step {s:4d}  train {loss.item():.3f}  val {vl:.3f}  ({time.time()-t0:.0f}s)")
    return hist


import math


def main():
    tr, te = corpus()
    train_ids, test_ids = encode(tr), encode(te)

    def run(log):
        log("== wren-corpus ==")
        log(f"train_chars {len(tr)}  test_chars {len(te)}")
        cfg = WrenConfig(vocab=256, ctx=64, d=64, n_layer=2, n_head=4, n_kv_head=2, ffn_mult=2.0)
        dense = Wren(cfg)
        npar = dense.n_params()
        log("== wren-fp32-init ==")
        log(f"params {npar}  d {cfg.d}  layers {cfg.n_layer}  ctx {cfg.ctx}")
        init = copy.deepcopy(dense.state_dict())
        log("== train-dense ==")
        hist_d = wren_train(dense, train_ids, steps=300, bs=32, lr=3e-3, seed=0,
                            log_every=50, val_ids=test_ids,
                            log=lambda s: log("dense " + s))
        dense_val = hist_d[-1][2]
        # 50% magnitude mask on the trained bird
        masks = make_masks(dense, 0.50, shuffled=False, seed=0)
        pruned = copy.deepcopy(dense)
        apply_masks(pruned, masks)
        sp = []
        for name, mod in pruned.named_modules():
            if isinstance(mod, nn.Linear):
                sp.append(float((mod.weight == 0).float().mean()))
        log("== wren-pruned ==")
        pval = wren_eval(pruned, test_ids)
        log(f"sparsity {sum(sp)/len(sp):.3f}  val {pval:.4f}  after_dense_val {dense_val:.4f}")
        # Winning ticket: rewind to init, retrain with the mask
        ticket = Wren(cfg)
        ticket.load_state_dict(init)
        log("== train-ticket ==")
        hist_t = train_masked(ticket, train_ids, masks, steps=300, seed=0,
                              val_ids=test_ids, log=log, label="ticket")
        # Random ticket: shuffled mask, same sparsity, same init
        rand_masks = make_masks(dense, 0.50, shuffled=True, seed=1)
        rand = Wren(cfg)
        rand.load_state_dict(init)
        log("== train-random-mask ==")
        hist_r = train_masked(rand, train_ids, rand_masks, steps=300, seed=0,
                              val_ids=test_ids, log=log, label="random")
        # Continue training the pruned net, no rewind
        cont = copy.deepcopy(pruned)
        log("== train-continue ==")
        hist_c = train_masked(cont, train_ids, masks, steps=300, seed=1,
                              val_ids=test_ids, log=log, label="continue")
        out = {
            "train_chars": len(tr), "test_chars": len(te), "params": npar,
            "dense_val": float(dense_val), "pruned_val": float(pval),
            "ticket_val": float(hist_t[-1][2]),
            "random_val": float(hist_r[-1][2]),
            "continue_val": float(hist_c[-1][2]),
            "sparsity": float(sum(sp) / len(sp)),
            "dense_hist": hist_d, "ticket_hist": hist_t,
            "random_hist": hist_r, "continue_hist": hist_c,
        }
        log("== lottery-summary ==")
        log(f"dense {out['dense_val']:.4f}  pruned {out['pruned_val']:.4f}  "
            f"ticket {out['ticket_val']:.4f}  random {out['random_val']:.4f}  "
            f"continue {out['continue_val']:.4f}")
        return out
    C.cached("lottery", run)


if __name__ == "__main__":
    main()
