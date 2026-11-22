"""Shared helpers for the Chapter 54 lab: the Chapter 24 Scribe, metrics, cache."""
import gc, json, os, sys, warnings, copy, math
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import torch.nn as nn
from kiln import ROOT, scribe
from kiln.train import sft
from kiln.artefact.package import load as load_adapter, merge_dense, merge_requantize
from kiln.quant.formats import max_abs, rmse

sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)

# Reuse Chapter 53's evaluation helpers and the merged-fp32 cache if present.
# Load by file path so this module is not confused with ch54/common.py.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("ch53_common", ROOT / "ch53" / "common.py")
c53 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(c53)

RES = ROOT / "ch54" / "results.json"
ART = ROOT / "projects" / "scribe" / "artifacts" / "juno-scribe-lora-r8"
QLORA_ART = ROOT / "projects" / "scribe" / "artifacts" / "juno-scribe-qlora-r16"
BASE = "EleutherAI/pythia-14m"
CACHE_SD = ROOT / "ch54" / "merged_fp32.pt"
# Prefer a copy in this chapter; fall back to the Chapter 53 cache.
CACHE_FALLBACK = ROOT / "ch53" / "merged_fp32.pt"
SKIP_HEAD = ("embed_out", "lm_head")
CALIB_N = 32
PPL_MAX = 192
GGUF_DIR = ROOT / "ch54" / "gguf"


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


def load_unmerged():
    """Load the Chapter 24 LoRA on the base, template restored, not merged."""
    model, tok = sft.load(BASE)
    model, tok, cfg = load_adapter(ART, model, tok, restore_template=True,
                                   check=True, check_fingerprint=True)
    model.eval()
    return model, tok, cfg


def load_merged_scribe():
    """Dense fp32 merge of the Chapter 24 LoRA, cached as a state dict."""
    model, tok = sft.load(BASE)
    tmpl = ART / "chat_template.jinja"
    if tmpl.exists():
        tok.chat_template = tmpl.read_text()
    src = CACHE_SD if CACHE_SD.exists() else (CACHE_FALLBACK if CACHE_FALLBACK.exists() else None)
    if src is not None:
        model.load_state_dict(torch.load(src, map_location="cpu", weights_only=True))
        if src != CACHE_SD:
            torch.save(model.state_dict(), CACHE_SD)
    else:
        model, tok, _cfg = load_adapter(ART, model, tok, restore_template=True,
                                        check=True, check_fingerprint=True)
        merge_dense(model)
        torch.save(model.state_dict(), CACHE_SD)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def clone_merged():
    model, tok = load_merged_scribe()
    return model, tok


conversation_ids = c53.conversation_ids
perplexity = c53.perplexity
logit_gap = c53.logit_gap
evaluate_scribe = c53.evaluate_scribe
probe_text = c53.probe_text
calib_and_eval_rows = c53.calib_and_eval_rows
iter_linears = c53.iter_linears
skip_module = c53.skip_module
param_bill = c53.param_bill
stored_rest_bytes = c53.stored_rest_bytes


@torch.no_grad()
def collect_imatrix(model, batches, skip=SKIP_HEAD):
    """Per-Linear mean of squared inputs, the llama.cpp imatrix idea."""
    acc, count = {}, {}
    hooks = []
    def hook_for(name):
        def hook(_m, inputs, _out):
            x = inputs[0].detach().float()
            val = x.reshape(-1, x.shape[-1]).pow(2).sum(0)
            n = x.reshape(-1, x.shape[-1]).shape[0]
            if name not in acc:
                acc[name] = val.cpu()
                count[name] = n
            else:
                acc[name] += val.cpu()
                count[name] += n
        return hook
    for name, mod in iter_linears(model, skip=skip):
        hooks.append(mod.register_forward_hook(hook_for(name)))
    model.eval()
    for ids in batches:
        model(ids)
    for h in hooks:
        h.remove()
    return {k: (acc[k] / max(count[k], 1)) for k in acc}


def pack_report(model, tok, kind, packed, rest, ppl, gap, grades, extra=None):
    total = int(rest)
    params = sum(p.numel() for p in model.parameters())
    bpw = 8 * total / max(params, 1)
    row = {
        "kind": kind, "packed": int(packed), "total_stored": total,
        "bpw": round(bpw, 3), "ppl": float(ppl),
        "logit_max": float(gap[0]) if gap else None,
        "logit_rmse": float(gap[1]) if gap else None,
        "argmax": float(gap[2]) if gap else None,
        "format": grades.get("format") if grades else None,
        "all": grades.get("all") if grades else None,
        "stopped": grades.get("stopped") if grades else None,
    }
    if extra:
        row.update(extra)
    return row
