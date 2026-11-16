"""Train a Scribe LoRA and a Scribe QLoRA, then package each adapter."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ART, cached, release, train_adapter
from kiln.artefact import package, list_files, delta_norm
from kiln.peft import merge_all, unmerge_all


def _run(kind, key, dest_name):
    def fn(log):
        model, tok, training, hist, sample = train_adapter(log, kind=kind)
        dnorm, dnumel = delta_norm(model)
        log(f"delta frobenius {dnorm:.4f}  delta elems {dnumel}")
        dest = ART / dest_name
        info = package(model, tok, dest, training=training, include_template=True)
        rows, man = list_files(dest)
        log(f"package {dest}  tensors {info['n_tensors']}  bytes {man['total_bytes']}")
        for r in rows:
            log(f"  {r['name']:32s}  {r['bytes']:8d}  {r['sha256'][:16]}")
        out = {
            "training": training, "hist": hist, "sample": sample,
            "package": {"dir": info["dir"], "n_tensors": info["n_tensors"],
                        "total_bytes": man["total_bytes"],
                        "files": rows, "config": info["config"],
                        "delta_norm": dnorm, "delta_elems": dnumel},
        }
        release(model, tok)
        return out
    return cached(key, fn)


if __name__ == "__main__":
    print("== train-lora ==")
    _run("LORA", "train-lora", "juno-scribe-lora-r16")
    print("== train-qlora ==")
    _run("QLORA", "train-qlora", "juno-scribe-qlora-r16")
