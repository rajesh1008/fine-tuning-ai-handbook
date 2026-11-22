"""Shared helpers for the Chapter 56 lab: Scribe export, ORT sessions, SOAP grades."""
import gc, json, math, os, sys, time, warnings
from pathlib import Path as _Path
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import torch
from kiln import ROOT, scribe
from kiln.train import sft
from kiln.onnx import (
    LogitsWrapper, inspect_graph, make_session, run_copy, run_with_io_binding, time_runs,
)

sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("ch55_common", ROOT / "ch55" / "common.py")
c55 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(c55)
c53 = c55.c53

RES = ROOT / "ch56" / "results.json"
ART = ROOT / "ch56" / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
FP32_ONNX = ART / "scribe_fp32.onnx"
INT8_ONNX = ART / "scribe_int8.onnx"
THREADS = 2
MAX_NEW = 72
PPL_MAX = 192
BASE = c55.BASE


def results():
    return json.loads(RES.read_text()) if RES.exists() else {}


def cached(key, fn):
    r = results()
    print(f"== {key} ==")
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


def drop(*objs):
    for o in objs:
        del o
    gc.collect()


def load_merged_scribe():
    model, tok = c55.load_merged_scribe()
    if hasattr(tok, "clean_up_tokenization_spaces"):
        tok.clean_up_tokenization_spaces = False
    return model, tok


def eval_rows():
    _train, test = scribe.splits()
    return test


def calib_rows():
    train, _test = scribe.splits()
    return train[:32]


def ppl_batches(tok, rows=None):
    return c53.conversation_ids(tok, rows or eval_rows(), max_len=PPL_MAX)


def file_bytes(path):
    return _Path(path).stat().st_size


class OrtEngine:
    """A logits-only ONNX Runtime engine with greedy generation and PPL."""

    def __init__(self, path, level="ALL", threads=THREADS, invert_mask=False, io_bind=False, providers=None):
        self.session = make_session(path, level=level, threads=threads, providers=providers)
        self.invert_mask = invert_mask
        self.io_bind = io_bind
        self.path = str(path)
        self.level = level
        self.providers = list(self.session.get_providers())

    def _mask(self, mask):
        if self.invert_mask:
            return (1 - mask).astype(mask.dtype)
        return mask

    def logits_np(self, input_ids, attention_mask):
        attention_mask = self._mask(attention_mask)
        if self.io_bind:
            return run_with_io_binding(self.session, input_ids, attention_mask)
        return run_copy(self.session, input_ids, attention_mask)

    def logits(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        arr = self.logits_np(input_ids.cpu().numpy(), attention_mask.cpu().numpy())
        return torch.from_numpy(np.asarray(arr))

    @torch.no_grad()
    def perplexity(self, batches):
        nll, ntok = 0.0, 0
        for ids in batches:
            mask = torch.ones_like(ids)
            logits = self.logits(ids, mask)
            logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
            tgt = ids[:, 1:]
            nll += float(-logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum())
            ntok += int(tgt.numel())
        return math.exp(nll / max(ntok, 1)), ntok

    @torch.no_grad()
    def generate(self, tok, convs, max_new=MAX_NEW, bs=8):
        tok.padding_side = "left"
        outs = []
        eos, pad = tok.eos_token_id, tok.pad_token_id
        for i in range(0, len(convs), bs):
            texts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
                     for m in convs[i:i + bs]]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
            ids, mask = enc["input_ids"], enc["attention_mask"]
            pieces = []
            stopped = [False] * ids.shape[0]
            for _ in range(max_new):
                nxt = self.logits(ids, mask)[:, -1, :].argmax(-1)
                for b in range(ids.shape[0]):
                    if stopped[b]:
                        nxt[b] = pad
                    elif int(nxt[b]) == eos:
                        stopped[b] = True
                ids = torch.cat([ids, nxt.unsqueeze(-1)], 1)
                ones = (nxt != pad).long().unsqueeze(-1)
                mask = torch.cat([mask, ones], 1)
                pieces.append(nxt)
            new = torch.stack(pieces, 1)
            for b in range(new.shape[0]):
                g = new[b]
                text = tok.decode(g[g != pad], skip_special_tokens=True)
                outs.append((text, int((g != pad).sum()), bool((g == eos).any())))
        return outs


def grade_engine(engine, tok, rows, log, label, batches, ref_logits=None, probe_ids=None, probe_mask=None):
    t0 = time.time()
    outs = engine.generate(tok, [scribe.messages(e, False) for e in rows])
    gen_s = time.time() - t0
    g = [scribe.grade(o[0], e["record"]) for o, e in zip(outs, rows)]
    s = scribe.summarise(g)
    s["stopped"] = round(sum(o[2] for o in outs) / len(outs), 3)
    s["mean_new_tokens"] = round(sum(o[1] for o in outs) / len(outs), 1)
    ppl, ntok = engine.perplexity(batches)
    gap = rmse = argmax = None
    if ref_logits is not None and probe_ids is not None:
        got = engine.logits(probe_ids, probe_mask)
        t = min(got.shape[1], ref_logits.shape[1])
        a, b = got[:, :t].float(), ref_logits[:, :t].float()
        gap = float((a - b).abs().max())
        rmse = float(torch.sqrt(((a - b) ** 2).mean()))
        argmax = float((a.argmax(-1) == b.argmax(-1)).float().mean())
    log(f"{label}  format {s['format']}  all {s['all']}  stopped {s['stopped']}  "
        f"mean_new_tokens {s['mean_new_tokens']}  ppl {ppl:.4f}  tokens {ntok}  "
        f"gen_s {gen_s:.2f}  providers {engine.providers}")
    if gap is not None:
        log(f"{label}  logit_max {gap:.6f}  logit_rmse {rmse:.6f}  argmax {argmax:.4f}")
    return {
        "format": s["format"], "all": s["all"], "stopped": s["stopped"],
        "S": s.get("S"), "O": s.get("O"), "A": s.get("A"), "P": s.get("P"),
        "mean_new_tokens": s["mean_new_tokens"], "ppl": ppl, "tokens": ntok,
        "gen_s": gen_s, "providers": engine.providers,
        "logit_max": gap, "logit_rmse": rmse, "argmax": argmax,
    }


def probe_batch(tok):
    text = c53.probe_text(tok)
    enc = tok(text, return_tensors="pt", add_special_tokens=False)
    return enc["input_ids"], enc.get("attention_mask", torch.ones_like(enc["input_ids"]))
