"""One-step Dose environment used by the Chapter 31 trainer and by a reader-facing API."""
from kiln.rewards.verifiers.dose import verify_dose, verify_dose_buggy_weight

from .problems import make_splits


class DoseEnv:
    """`reset` returns a prompt; `step` scores a completion and ends the episode."""

    def __init__(self, split="train", seed=31, verifier="dose"):
        self.train, self.test = make_splits(seed=seed)
        self.pool = list(self.train if split == "train" else self.test)
        self.verifier_name = verifier
        self.i = 0
        self.problem = None

    def reset(self, problem=None):
        if problem is None:
            self.problem = self.pool[self.i % len(self.pool)]
            self.i += 1
        else:
            self.problem = problem
        return self.problem["prompt"]

    # [listing: dose-env]
    def step(self, completion):
        """Score a single completion. The episode is always one turn long."""
        fn = verify_dose_buggy_weight if self.verifier_name == "buggy_weight" else verify_dose
        reward, info = fn(self.problem, completion)
        return float(reward), True, {**info, "prompt_id": self.problem["prompt_id"]}
    # [/listing]
