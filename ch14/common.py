"""Shared helpers for the Chapter 14 lab: load Wren checkpoints and cache every run's log and numbers,
so a rerun reprints the recorded output instead of training again."""
import json, sys
import torch
from kiln import ROOT
from kiln.wren import Wren, WrenConfig
sys.stdout.reconfigure(line_buffering=True)
torch.set_num_threads(2)                     # the box is shared: two threads, no more
RES = ROOT / "ch14" / "results.json"
CK = ROOT / "checkpoints"

def load(name="wren_ch05"):
    ck = torch.load(CK / f"{name}.pt")
    m = Wren(WrenConfig(**ck["cfg"])); m.load_state_dict(ck["state"]); return m

def save(m, name): torch.save({"cfg": m.c.__dict__, "state": m.state_dict()}, CK / f"{name}.pt")

def results(): return json.loads(RES.read_text()) if RES.exists() else {}

# [listing: cached]
def cached(key, fn, ckpt=None):
    """Run fn(log) once; store its log lines and return value. Reprint on later runs."""
    r = results()
    if key in r and (ckpt is None or (CK / f"{ckpt}.pt").exists()):
        for l in r[key]["log"]: print(l)
        return r[key]["value"]
    lines = []
    def log(s): print(s); lines.append(s)
    v = fn(log)
    r = results(); r[key] = {"log": lines, "value": v}; RES.write_text(json.dumps(r, indent=1))
    return v

# [/listing]
def acc_line(name, a):
    return f"{name:22s} all {a[0]:.3f}  carry {a[1]:.3f}  no-carry {a[2]:.3f}"
