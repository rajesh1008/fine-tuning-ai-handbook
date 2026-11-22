"""Shared helpers for the Chapter 55 lab: merged Scribe, activations, metrics."""
import gc, json, os, sys, warnings, copy, math, time
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import torch.nn as nn
from kiln import ROOT, scribe
from kiln.train import sft

sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("ch53_common", ROOT / "ch53" / "common.py")
c53 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(c53)

RES = ROOT / "ch55" / "results.json"
CACHE_SD = ROOT / "ch54" / "merged_fp32.pt"
CACHE_FALLBACK = ROOT / "ch53" / "merged_fp32.pt"
BASE = "EleutherAI/pythia-14m"
ART = ROOT / "projects" / "scribe" / "artifacts" / "juno-scribe-lora-r8"
SKIP_HEAD = ("embed_out", "lm_head")
CALIB_N = 32
PPL_MAX = 192
HIDDEN = 128
INTERMEDIATE = 512
N_LAYERS = 6
N_HEADS = 4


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


def load_merged_scribe():
    """Dense fp32 merge of the Chapter 24 LoRA, reused from the Chapter 53/54 cache."""
    model, tok = sft.load(BASE)
    tmpl = ART / "chat_template.jinja"
    if tmpl.exists():
        tok.chat_template = tmpl.read_text()
    src = CACHE_SD if CACHE_SD.exists() else (CACHE_FALLBACK if CACHE_FALLBACK.exists() else None)
    if src is None:
        raise FileNotFoundError("no merged_fp32.pt cache in ch54/ or ch53/")
    model.load_state_dict(torch.load(src, map_location="cpu", weights_only=True))
    model.eval()
    return model, tok


def clone_merged():
    model, tok = load_merged_scribe()
    return model, tok


perplexity = c53.perplexity
evaluate_scribe = c53.evaluate_scribe
probe_text = c53.probe_text
calib_and_eval_rows = c53.calib_and_eval_rows
iter_linears = c53.iter_linears
skip_module = c53.skip_module
param_bill = c53.param_bill
conversation_ids = c53.conversation_ids
logit_gap = c53.logit_gap


@torch.no_grad()
def collect_act_l2(model, batches, skip=SKIP_HEAD):
    """Per-input-channel L2 of the activations that flow into each Linear."""
    acc, hooks = {}, []
    def hook_for(name):
        def hook(_m, inputs, _out):
            x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
            val = x.pow(2).sum(0).cpu()
            acc[name] = acc[name] + val if name in acc else val
        return hook
    for name, mod in iter_linears(model, skip=skip):
        hooks.append(mod.register_forward_hook(hook_for(name)))
    model.eval()
    for ids in batches:
        model(ids)
    for h in hooks:
        h.remove()
    return {k: v.sqrt() for k, v in acc.items()}


def body_nonzero(model, skip=SKIP_HEAD):
    nz, n = 0, 0
    for name, mod in iter_linears(model, skip=skip):
        n += mod.weight.numel()
        nz += int((mod.weight.detach() != 0).sum())
    return nz, n, 1.0 - nz / max(n, 1)


def param_count(model):
    return int(sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def forward_seconds(model, tok, n=16, ctx=64, repeats=3):
    """Wall-clock of a short frozen forward pass, a cost meter, not a kernel benchmark."""
    ids = torch.randint(0, min(tok.vocab_size, 1000), (n, ctx), dtype=torch.long)
    model.eval()
    model(ids)  # warmup
    t0 = time.perf_counter()
    for _ in range(repeats):
        model(ids)
    return (time.perf_counter() - t0) / repeats


def grade_pack(model, tok, eval_rows, ppl_batches, log, label, ref_logits=None, probe=None):
    ppl, ntok = perplexity(model, ppl_batches)
    grades, _ = evaluate_scribe(model, tok, eval_rows, log)
    gap = None
    if ref_logits is not None and probe is not None:
        gap = logit_gap(model, ref_logits, tok, probe)
        log(f"logit_max {gap[0]:.5f}  logit_rmse {gap[1]:.5f}  argmax {gap[2]:.4f}")
    nz, n, sp = body_nonzero(model)
    npar = param_count(model)
    log(f"{label}  ppl {ppl:.4f}  tokens {ntok}  format {grades['format']}  "
        f"all {grades['all']}  stopped {grades['stopped']}  "
        f"sparsity {sp:.3f}  body_nz {nz}/{n}  params {npar}")
    row = {
        "label": label, "ppl": float(ppl), "tokens": int(ntok),
        "format": grades.get("format"), "all": grades.get("all"),
        "stopped": grades.get("stopped"),
        "S": grades.get("S"), "O": grades.get("O"),
        "A": grades.get("A"), "P": grades.get("P"),
        "mean_new_tokens": grades.get("mean_new_tokens"),
        "sparsity": float(sp), "body_nz": int(nz), "body_n": int(n),
        "params": int(npar),
    }
    if gap is not None:
        row["logit_max"] = float(gap[0])
        row["argmax"] = float(gap[2])
    return row
