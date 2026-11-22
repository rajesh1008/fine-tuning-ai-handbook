"""Thin re-evaluation of existing Dose checkpoints on the carved boards."""
import importlib.util
import sys
import time
from pathlib import Path

import torch

from kiln import ROOT
from projects.juno3.common import results, save_results

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

# Load Chapter 72 helpers under unique module names so they do not
# collide with projects.juno3.common.
c72 = _load("ch72_common_for_ch73", ROOT / "ch72" / "common.py")
# train_curve does "from common import ..."; point that name at ch72.
sys.modules["common"] = c72
sys.path.insert(0, str(ROOT / "ch72"))
tc = _load("ch72_train_for_ch73", ROOT / "ch72" / "train_curve.py")
load_wren = c72.load_wren
evaluate = tc.evaluate
load_rows = tc.load_rows

CK = ROOT / "checkpoints"
START = CK / "wren_ch32_cot.pt"
CLERK320 = CK / "wren_ch72_steps320.pt"
EXPECT = {
    "start_test": 2 / 49,
    "start_hidden": 0 / 49,
    "clerk320_test": 2 / 49,
    "clerk320_hidden": 0 / 49,
}


def score_ckpt(path, test, hidden, log):
    t0 = time.time()
    model = load_wren(path.stem)
    test_s = evaluate(model, test, max_new=160)
    hidden_s = evaluate(model, hidden, max_new=160)
    wall = time.time() - t0
    log(
        f"reeval {path.name}  test_p {test_s['process']:.3f}  "
        f"hidden_p {hidden_s['process']:.3f}  n_test {test_s['n']}  "
        f"n_hidden {hidden_s['n']}  wall_s {wall:.1f}"
    )
    return {
        "path": str(path),
        "test_process": test_s["process"],
        "hidden_process": hidden_s["process"],
        "test_n": test_s["n"],
        "hidden_n": hidden_s["n"],
        "wall_s": wall,
    }


def agree(measured, expected, tol=1e-9):
    return abs(float(measured) - float(expected)) <= tol


if __name__ == "__main__":
    def log(s):
        print(s, flush=True)
    print("=== reeval ===")
    test = load_rows("test")
    hidden = load_rows("hidden")
    log(f"boards  test {len(test)}  hidden {len(hidden)}")
    out = {}
    if not START.exists() or not CLERK320.exists():
        raise SystemExit(f"missing checkpoint: start={START.exists()} clerk320={CLERK320.exists()}")
    torch.set_num_threads(1)
    out["start"] = score_ckpt(START, test, hidden, log)
    out["clerk320"] = score_ckpt(CLERK320, test, hidden, log)
    out["match_start_test"] = int(agree(out["start"]["test_process"], EXPECT["start_test"]))
    out["match_start_hidden"] = int(agree(out["start"]["hidden_process"], EXPECT["start_hidden"]))
    out["match_clerk320_test"] = int(agree(out["clerk320"]["test_process"], EXPECT["clerk320_test"]))
    out["match_clerk320_hidden"] = int(agree(out["clerk320"]["hidden_process"], EXPECT["clerk320_hidden"]))
    out["match_all"] = int(all(out[k] for k in (
        "match_start_test", "match_start_hidden", "match_clerk320_test", "match_clerk320_hidden"
    )))
    log(
        f"reeval match  start_test {out['match_start_test']}  "
        f"start_hidden {out['match_start_hidden']}  "
        f"clerk320_test {out['match_clerk320_test']}  "
        f"clerk320_hidden {out['match_clerk320_hidden']}  all {out['match_all']}"
    )
    pack = results()
    pack["reeval"] = out
    save_results(pack)
