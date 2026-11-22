"""Framework and device probes: what is installed, what this box is, whether RAPL exists."""
import os, platform, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch60.common import *
import torch
from edge.lmstudio_sdk_demo import probe as probe_lmstudio
from edge.mlx_run import probe as probe_mlx


def rapl_present():
    p = Path("/sys/class/powercap")
    if not p.exists():
        return {"ok": False, "path": str(p), "entries": []}
    ents = [x.name for x in p.iterdir()]
    return {"ok": any("rapl" in e or "intel-rapl" in e for e in ents),
            "path": str(p), "entries": ents}


def run(log):
    names = ["llama_cpp", "ollama", "mlx", "mlx_lm", "executorch", "onnxruntime",
             "onnxruntime_genai", "lmstudio"]
    imports = {n: probe_import(n) for n in names}
    bins = {n: which(n) for n in ("ollama", "llama-cli", "llama-server", "llama-quantize", "adb")}
    for n, rec in imports.items():
        log(f"{n} ok={rec['ok']} {rec.get('version') or rec.get('error')}")
    for n, pth in bins.items():
        log(f"which {n} {pth}")
    rapl = rapl_present()
    log(f"rapl ok={rapl['ok']} entries {rapl['entries']}")
    lms = probe_lmstudio()
    mlx = probe_mlx()
    log(f"lmstudio_sdk ok={lms['ok']} mlx ok={mlx['ok']} machine {mlx['machine']}")
    rec = {
        "imports": imports,
        "bins": bins,
        "rapl": rapl,
        "lmstudio": lms,
        "mlx": mlx,
        "torch": torch.__version__,
        "cuda": bool(torch.cuda.is_available()),
        "onnxruntime": imports["onnxruntime"].get("version"),
        "platform": {"system": platform.system(), "machine": platform.machine(),
                     "processor": platform.processor(), "nproc": os.cpu_count(),
                     "sched_affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None},
        "threads": THREADS,
        "note": "Ollama, MLX, ExecuTorch and llama.cpp are not installed. Measurements use PyTorch and ONNX Runtime on this CPU.",
    }
    log(f"torch {rec['torch']} cuda {rec['cuda']} onnxruntime {rec['onnxruntime']} "
        f"nproc {rec['platform']['nproc']} affinity {rec['platform']['sched_affinity']}")
    return rec


def main():
    cached("frameworks", run)


if __name__ == "__main__":
    main()
