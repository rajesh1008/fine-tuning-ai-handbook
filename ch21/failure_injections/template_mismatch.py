"""Train with kiln's chat template, generate with an Alpaca-style one."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ALPACA, cached, run_scribe


def broken(log):
    return run_scribe(log, title="template-mismatch", infer_template=ALPACA)


def fixed(log):
    # Same training, same infer template as training (kiln default).
    return run_scribe(log, title="template-mismatch-fix")


if __name__ == "__main__":
    cached("template-mismatch", broken)
    cached("template-mismatch-fix", fixed)
