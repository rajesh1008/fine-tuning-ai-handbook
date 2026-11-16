"""LoRA with lora_alpha=0: the adapter is present and 'training', and does nothing."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LR_LORA, cached, run_scribe


def broken(log):
    return run_scribe(log, title="dead-adapter", peft=True, alpha=0, lr=LR_LORA,
                      do_eval=True)


def fixed(log):
    return run_scribe(log, title="dead-adapter-fix", peft=True, alpha=32, lr=LR_LORA,
                      do_eval=True)


if __name__ == "__main__":
    cached("dead-adapter", broken)
    cached("dead-adapter-fix", fixed)
