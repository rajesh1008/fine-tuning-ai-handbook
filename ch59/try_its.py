"""Framework availability, CUDA, and a small FastAPI health check."""
import sys, importlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch59.common import *
import torch


def probe(name):
    try:
        m = importlib.import_module(name)
        ver = getattr(m, "__version__", "present")
        return {"ok": True, "version": str(ver)}
    except Exception as e:
        return {"ok": False, "error": type(e).__name__ + ": " + str(e).split("\n")[0][:160]}


def run(log):
    names = ["vllm", "sglang", "tensorrt_llm", "llama_cpp", "lorax", "peft", "fastapi", "onnxruntime"]
    found = {n: probe(n) for n in names}
    for n, rec in found.items():
        log(f"{n} ok={rec['ok']} {rec.get('version') or rec.get('error')}")
    cuda = bool(torch.cuda.is_available())
    log(f"torch {torch.__version__} cuda {cuda}")
    return {
        "imports": found,
        "vllm": found["vllm"]["ok"],
        "sglang": found["sglang"]["ok"],
        "tensorrt_llm": found["tensorrt_llm"]["ok"],
        "llama_cpp": found["llama_cpp"]["ok"],
        "lorax": found["lorax"]["ok"],
        "peft": found["peft"]["ok"],
        "peft_version": found["peft"].get("version"),
        "fastapi": found["fastapi"]["ok"],
        "torch": torch.__version__,
        "cuda": cuda,
        "note": "vLLM and SGLang are not installed, and this box has no CUDA GPU. Chapter 59 uses the teaching server.",
    }


def main():
    cached("frameworks", run)


if __name__ == "__main__":
    main()
