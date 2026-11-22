"""Shared helpers for the Chapter 60 on-device and laptop lab."""
import gc, json, os, sys, warnings, time, resource, platform, shutil
from pathlib import Path
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import torch
from kiln import ROOT, scribe
import importlib.util as _ilu

sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)

_spec = _ilu.spec_from_file_location("ch57_common", ROOT / "ch57" / "common.py")
c57 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(c57)

_spec56 = _ilu.spec_from_file_location("ch56_common", ROOT / "ch56" / "common.py")
c56 = _ilu.module_from_spec(_spec56)
_spec56.loader.exec_module(c56)

RES = ROOT / "ch60" / "results.json"
ART = ROOT / "ch60" / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
THREADS = 2
MAX_NEW = 72
BASE = c57.BASE
PARAMS = 14_067_712
N_LAYERS, N_HEADS, HIDDEN = 6, 4, 128
HEAD_DIM = HIDDEN // N_HEADS
BLOCK_SIZE = 16
N_BLOCKS = 512
N_NOTES = 16  # first 16 held-out notes; official 64-note floor stays in ch57
ONNX_FP32 = c56.ART / "scribe_opt_ALL.onnx"
ONNX_INT8 = c56.ART / "scribe_int8.onnx"
MODELFILE = ROOT / "edge" / "Modelfile"
MODELFILE_INJECT = ROOT / "edge" / "Modelfile.notemplate"
# Energy envelopes, not RAPL measurements. This box has no /sys/class/powercap.
ENVELOPE_WATTS = (15, 45)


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


def drop(*objs):
    for o in objs:
        del o
    gc.collect()


def rss_bytes():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    return 0


def cpu_seconds():
    u = resource.getrusage(resource.RUSAGE_SELF)
    return u.ru_utime + u.ru_stime


def energy_envelope(cpu_s, watts=ENVELOPE_WATTS):
    return {f"J_at_{w}W": round(cpu_s * w, 3) for w in watts}


def kv_bytes_per_token(width_bytes=4):
    return 2 * N_LAYERS * N_HEADS * HEAD_DIM * width_bytes


load_merged_scribe = c57.load_merged_scribe
eval_rows = c57.eval_rows
prompt_ids = c57.prompt_ids
grade_outs = c57.grade_outs
decode_out = c57.decode_out


def notes(n=N_NOTES):
    return eval_rows()[:n]


def which(name):
    return shutil.which(name)


def probe_import(name):
    try:
        m = __import__(name)
        return {"ok": True, "version": str(getattr(m, "__version__", "present"))}
    except Exception as e:
        return {"ok": False, "error": type(e).__name__ + ": " + str(e).split("\n")[0][:200]}
