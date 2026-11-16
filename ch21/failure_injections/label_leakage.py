"""The 'held-out' set is a slice of the train set."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import N_EVAL, N_TRAIN, TEST, TRAIN, cached, run_scribe


def broken(log):
    leaky = TRAIN[:N_EVAL]
    return run_scribe(log, title="label-leakage",
                      val_examples=leaky, true_val_examples=TEST[:N_EVAL],
                      eval_examples=TEST[:N_EVAL], do_eval=True)


def fixed(log):
    return run_scribe(log, title="label-leakage-fix",
                      val_examples=TEST[:N_EVAL], true_val_examples=None,
                      eval_examples=TEST[:N_EVAL], do_eval=True)


if __name__ == "__main__":
    cached("label-leakage", broken)
    cached("label-leakage-fix", fixed)
