"""54.5: a straight-through 4-bit QAT on Wren, plus a short Scribe body QAT."""
import copy, time
import torch
import torch.nn as nn
from kiln import scribe
from kiln.wren import Wren, WrenConfig, encode, train as wren_train, evaluate as wren_eval
from kiln.quant.kquant import quant_block, apply_model as apply_kquant
import common as C


# [listing: fake-quant]
class FakeQuantLinear(nn.Module):
    """A Linear whose forward uses a K-quant reconstruction, STE on the way back."""

    def __init__(self, linear, kind="q4_k"):
        super().__init__()
        self.weight = nn.Parameter(linear.weight.detach().clone())
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone())
        self.kind = kind

    def forward(self, x):
        rec, _ = quant_block(self.weight, kind=self.kind)
        rec = self.weight + (rec - self.weight).detach()
        return nn.functional.linear(x, rec, self.bias)
# [/listing]


def swap_fakequant(model, kind="q4_k", skip=()):
    n = 0
    named = dict(model.named_modules())
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and not any(s in name for s in skip):
            parent, _, attr = name.rpartition(".")
            holder = model if not parent else named[parent]
            setattr(holder, attr, FakeQuantLinear(mod, kind=kind))
            n += 1
            named = dict(model.named_modules())
    return n


def corpus():
    train, test = scribe.splits()
    tr = "\n".join(e["record"] + "\n" + e["dictation"] for e in train)
    te = "\n".join(e["record"] + "\n" + e["dictation"] for e in test)
    return encode(tr), encode(te), len(tr), len(te)


def main():
    def run(log):
        out = {}
        ids_tr, ids_te, ntr, nte = corpus()
        cfg = WrenConfig(vocab=256, ctx=64, d=64, n_layer=2, n_head=4, n_kv_head=2, ffn_mult=2.0)
        steps, bs, lr = 300, 32, 3e-3
        log("== wren-corpus ==")
        log(f"train_chars {ntr}  test_chars {nte}  train_bytes {len(ids_tr)}  test_bytes {len(ids_te)}")

        torch.manual_seed(0)
        fp = Wren(cfg)
        log(f"== wren-fp32-init ==\nparams {fp.n_params()}  d {cfg.d}  layers {cfg.n_layer}  ctx {cfg.ctx}")
        log("== train-fp32 ==")
        hist_fp = wren_train(fp, ids_tr, steps=steps, bs=bs, lr=lr, seed=0, log_every=50,
                             val_ids=ids_te, log=lambda s: log("fp32 " + s))
        val_fp = wren_eval(fp, ids_te)
        log(f"fp32 final_val {val_fp:.4f}  last_train {hist_fp[-1][1]:.4f}")
        out["wren_params"] = fp.n_params()
        out["wren_fp32_val"] = val_fp
        out["wren_fp32_hist"] = hist_fp

        ptq = copy.deepcopy(fp)
        n, packed, rmse, nw = apply_kquant(ptq, kind="q4_k", skip=())
        val_ptq = wren_eval(ptq, ids_te)
        log("== wren-ptq ==")
        log(f"layers {n}  packed {packed}  weight_rmse {rmse:.6f}  val {val_ptq:.4f}")
        out["wren_ptq_val"] = val_ptq
        out["wren_ptq_rmse"] = rmse
        C.drop(ptq)

        torch.manual_seed(0)
        qat = Wren(cfg)
        nswap = swap_fakequant(qat, kind="q4_k")
        log(f"== wren-qat-swap ==\nswapped {nswap}")
        log("== train-qat ==")
        hist_q = wren_train(qat, ids_tr, steps=steps, bs=bs, lr=lr, seed=0, log_every=50,
                            val_ids=ids_te, log=lambda s: log("qat  " + s))
        val_q = wren_eval(qat, ids_te)
        log(f"qat final_val {val_q:.4f}  last_train {hist_q[-1][1]:.4f}")
        out["wren_qat_val"] = val_q
        out["wren_qat_hist"] = hist_q
        out["wren_swapped"] = nswap
        C.drop(fp)
        C.drop(qat)

        # Short QAT of the Scribe body, 20 steps, then bake and grade.
        model, tok = C.load_merged_scribe()
        nswap = 0
        named = dict(model.named_modules())
        for name, mod in list(model.named_modules()):
            if isinstance(mod, nn.Linear) and not any(s in name for s in C.SKIP_HEAD):
                parent, _, attr = name.rpartition(".")
                fq = FakeQuantLinear(mod, kind="q4_k")
                fq.weight.requires_grad_(True)
                setattr(named[parent], attr, fq)
                nswap += 1
        for p in model.parameters():
            p.requires_grad_(isinstance(p, nn.Parameter) and p.requires_grad)
        # only FakeQuant weights
        for m in model.modules():
            if isinstance(m, FakeQuantLinear):
                m.weight.requires_grad_(True)
        log(f"== scribe-qat-swap ==\nswapped {nswap}")
        train_rows = scribe.splits()[0][:128]
        ids = C.conversation_ids(tok, train_rows)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5)
        t0 = time.time()
        model.train()
        last = None
        for step in range(1, 21):
            batch = ids[(step - 1) % len(ids)]
            opt.zero_grad(set_to_none=True)
            loss = model(batch, labels=batch).loss
            loss.backward()
            opt.step()
            last = float(loss.detach())
            if step in (1, 5, 10, 20):
                log(f"scribe-qat step {step:3d}  train {last:.4f}  ({time.time()-t0:.0f}s)")
        model.eval()
        baked, _ = C.load_merged_scribe()
        for name, mod in model.named_modules():
            if isinstance(mod, FakeQuantLinear):
                rec, _ = quant_block(mod.weight.data, kind="q4_k")
                target = dict(baked.named_modules()).get(name)
                if target is not None and hasattr(target, "weight"):
                    target.weight.data.copy_(rec.to(target.weight.dtype))
        _, test = C.calib_and_eval_rows()
        batches = C.conversation_ids(tok, test)
        ppl_qat, nt = C.perplexity(baked, batches)
        log(f"== scribe-qat-ppl ==\nppl {ppl_qat:.4f}  tokens {nt}")
        grades_qat, _ = C.evaluate_scribe(baked, tok, test, log)
        log("scribe qat  format {format}  all {all}  stopped {stopped}".format(**grades_qat))
        out["scribe_qat"] = {"ppl": ppl_qat, "grades": grades_qat, "steps": 20, "last_train": last, "tokens": nt}
        C.drop(model)
        C.drop(baked)
        return out

    C.cached("qat", run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
