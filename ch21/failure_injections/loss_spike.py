"""One step whose completion tokens have been replaced with random ids."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import cached, run_scribe


def broken(log):
    return run_scribe(log, title="loss-spike", spike_at=8, skip_spikes=False,
                      do_eval=False)


def fixed(log):
    # Same bad batch, but the trainer skips the update when the monitor would fire.
    return run_scribe(log, title="loss-spike-fix", spike_at=8, skip_spikes=True,
                      do_eval=False)


if __name__ == "__main__":
    cached("loss-spike", broken)
    cached("loss-spike-fix", fixed)
