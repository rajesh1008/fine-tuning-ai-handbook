"""Log the sum of micro-batch means instead of the token-weighted average."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import cached, run_scribe


def broken(log):
    # accum=8, mb=1 matches the Chapter 16 bug: the logged loss is a sum of eight means.
    return run_scribe(log, title="exploding-accum", mb=1, accum=8, scale="none",
                      do_eval=False)


def fixed(log):
    return run_scribe(log, title="exploding-accum-fix", mb=1, accum=8, scale="token",
                      do_eval=False)


if __name__ == "__main__":
    cached("exploding-accum", broken)
    cached("exploding-accum-fix", fixed)
