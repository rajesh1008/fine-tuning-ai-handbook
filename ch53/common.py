"""Shared helpers for the Chapter 53 lab: the merged Juno Scribe, metrics, caches."""
import gc, json, os, sys, warnings, math
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import torch.nn as nn
from kiln import ROOT, scribe
from kiln.train import sft
from kiln.artefact.package import load as load_adapter, merge_dense
from kiln.quant.formats import max_abs, rmse, roundtrip_fp, stored_bytes_fp, quant_q4_0
from kiln.quant.int8_from_scratch import roundtrip_int
from kiln.peft.qlora import dequantize, quantize, stored_bytes as nf4_stored

sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)

RES = ROOT / "ch53" / "results.json"
ART = ROOT / "projects" / "scribe" / "artifacts" / "juno-scribe-lora-r8"
BASE = "EleutherAI/pythia-14m"
CACHE_SD = ROOT / "ch53" / "merged_fp32.pt"
SKIP_HEAD = ("embed_out", "lm_head")
CALIB_N = 32
PPL_MAX = 192


def results():
    return json.loads(RES.read_text()) if RES.exists() else {}


def cached(key, fn):
    r = results()
    if key in r:
        for l in r[key]["log"]:
            print(l)
        return r[key]["value"]
    lines = []
    def log(s):
        print(s)
        lines.append(s)
    v = fn(log)
    r = results()
    r[key] = {"log": lines, "value": v}
    RES.write_text(json.dumps(r, indent=1))
    return v


def drop(model=None):
    if model is not None:
        del model
    gc.collect()


def load_base():
    return sft.load(BASE)


def load_merged_scribe():
    """Load the Chapter 24 shipped LoRA, merge it to dense fp32, and return (model, tok)."""
    model, tok = sft.load(BASE)
    tmpl = ART / "chat_template.jinja"
    if tmpl.exists():
        tok.chat_template = tmpl.read_text()
    if CACHE_SD.exists():
        model.load_state_dict(torch.load(CACHE_SD, map_location="cpu", weights_only=True))
    else:
        model, tok, _cfg = load_adapter(ART, model, tok, restore_template=True,
                                        check=True, check_fingerprint=True)
        merge_dense(model)
        torch.save(model.state_dict(), CACHE_SD)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def param_bill(model):
    rows = []
    total = 0
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        kind = "other"
        if "embed_in" in name or name.endswith("embed_in.weight"):
            kind = "embed"
        elif "embed_out" in name or "lm_head" in name:
            kind = "head"
        elif p.ndim == 1 or "norm" in name or "ln" in name:
            kind = "norm"
        elif p.ndim == 2:
            kind = "linear"
        rows.append((name, n, kind, tuple(p.shape), p.dtype))
    return rows, total


def skip_module(name, skip):
    return any(s in name for s in skip)


def iter_linears(model, skip=()):
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and not skip_module(name, skip):
            yield name, mod


def apply_weight_fn(model, fn, skip=()):
    """Replace each selected Linear weight with fn(name, weight) -> reconstructed tensor."""
    n, bytes_acc, err_acc, count = 0, 0, 0.0, 0
    for name, mod in iter_linears(model, skip):
        W = mod.weight.data
        rec, nbytes = fn(name, W)
        err_acc += (W.float() - rec.float()).pow(2).sum().item()
        count += W.numel()
        bytes_acc += int(nbytes)
        mod.weight.data.copy_(rec.to(mod.weight.dtype))
        n += 1
    rmse = math.sqrt(err_acc / max(count, 1))
    return n, bytes_acc, rmse, count


def apply_roundtrip_int(model, bits=8, symmetric=True, axis=0, group=None, skip=(), broken=False):
    def fn(_n, W):
        rec, nbytes = roundtrip_int(W, bits=bits, symmetric=symmetric, axis=axis,
                                    group=group, broken=broken)
        return rec, nbytes
    return apply_weight_fn(model, fn, skip=skip)


def apply_roundtrip_fp(model, kind, skip=()):
    def fn(_n, W):
        rec, nbytes = roundtrip_fp(W, kind)
        return rec, nbytes
    return apply_weight_fn(model, fn, skip=skip)


def apply_q4_0(model, skip=()):
    def fn(_n, W):
        return quant_q4_0(W)
    return apply_weight_fn(model, fn, skip=skip)


def apply_nf4(model, block=64, double=True, skip=()):
    def fn(_n, W):
        packed, scales, scale2, n, n_scale, shape = quantize(W, kind="nf4", block=block, double=double)
        rec = dequantize(packed, scales, scale2, n, shape, kind="nf4", block=block, double=double)
        return rec, nf4_stored(n, block=block, double=double)
    return apply_weight_fn(model, fn, skip=skip)


def stored_rest_bytes(model, skip, counted_linear_bytes):
    """fp32 bytes of everything we did not pack, plus the packed Linear bytes."""
    rest = 0
    named = dict(model.named_modules())
    for name, p in model.named_parameters():
        parent = name.rsplit(".", 1)[0]
        mod = named.get(parent)
        if isinstance(mod, nn.Linear) and not skip_module(parent, skip):
            continue
        rest += p.numel() * 4
    return rest + counted_linear_bytes


@torch.no_grad()
def conversation_ids(tok, rows, max_len=PPL_MAX, completion_only=False):
    """Tokenise chat-formatted Scribe conversations for calibration or PPL."""
    out = []
    for e in rows:
        msgs = scribe.messages(e, True)
        text = tok.apply_chat_template(msgs, tokenize=False).rstrip("\n")
        ids = tok(text, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        if len(ids) < 2:
            continue
        out.append(torch.tensor([ids], dtype=torch.long))
    return out


@torch.no_grad()
def perplexity(model, batches):
    nll, ntok = 0.0, 0
    model.eval()
    for ids in batches:
        out = model(ids, labels=ids)
        n = ids.numel() - 1
        nll += float(out.loss) * n
        ntok += n
    return math.exp(nll / max(ntok, 1)), ntok


@torch.no_grad()
def logit_gap(model, ref_logits, tok, text):
    ids = tok(text, return_tensors="pt", add_special_tokens=False)
    logits = model(**ids).logits.float()
    # Compare on the overlapping time/vocab slice in case of a shift, but both are the same model.
    t = min(logits.shape[1], ref_logits.shape[1])
    a, b = logits[:, :t], ref_logits[:, :t]
    return max_abs(a, b), rmse(a, b), float((a.argmax(-1) == b.argmax(-1)).float().mean())


def evaluate_scribe(model, tok, rows, log, n=None):
    model.eval()
    rows = rows[:n] if n else rows
    outs = sft.generate(model, tok, [scribe.messages(e, False) for e in rows])
    g = [scribe.grade(o[0], e["record"]) for o, e in zip(outs, rows)]
    s = scribe.summarise(g)
    s["stopped"] = round(sum(o[2] for o in outs) / len(outs), 3)
    s["mean_new_tokens"] = round(sum(o[1] for o in outs) / len(outs), 1)
    log("  ".join(f"{k} {v}" for k, v in s.items()))
    return s, outs


def probe_text(tok):
    e = scribe.splits()[1][0]
    return tok.apply_chat_template(scribe.messages(e, False), add_generation_prompt=True, tokenize=False)


def calib_and_eval_rows():
    train, test = scribe.splits()
    return train[:CALIB_N], test


def tensor_report(name, orig, rec, nbytes, log):
    log(f"{name}  rmse {rmse(orig, rec):.6f}  max_abs {max_abs(orig, rec):.6f}  "
        f"stored {nbytes}  fp32 {orig.numel() * 4}  ratio {nbytes / (orig.numel() * 4):.4f}")
