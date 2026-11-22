"""Process reward models: score a reasoning trace step by step, then aggregate.

A process reward model (PRM) assigns a score to each written step, not only to
the finished answer. The functions here know nothing about veterinary dosing;
they split text, score a list of steps with any `score_texts` model, and reduce
those scores to one number. Chapter 33 wires them to Juno Dose.
"""
import re

import torch
import torch.nn.functional as F


# [listing: split-steps]
def split_steps(text):
    """Split a trace into a work clause and a final amount or refusal, when present."""
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    parts = re.split(r"(?=(?:Dose\s*:|Do not give))", text, maxsplit=1)
    return [p.strip() for p in parts if p.strip()]
# [/listing]


def work_step(text):
    steps = split_steps(text)
    if not steps:
        return ""
    if len(steps) == 1:
        return steps[0]
    return steps[0]


def final_step(text):
    steps = split_steps(text)
    return steps[-1] if steps else ""


# [listing: aggregate]
def aggregate(scores, how="min"):
    """Reduce step scores to one number. min does not let a last 1 rescue a 0."""
    vals = scores.detach().float() if torch.is_tensor(scores) else torch.tensor(list(scores or []), dtype=torch.float32)
    if vals.numel() == 0:
        return 0.0
    how = (how or "min").lower()
    table = {"min": float(vals.min()), "last": float(vals[-1]),
             "mean": float(vals.mean()), "prod": float(vals.clamp(0, 1).prod())}
    if how not in table:
        raise ValueError(how)
    return table[how]
# [/listing]


def prm_bce_loss(scores, labels):
    """Binary step classification: scores are raw logits, labels are 0 or 1."""
    target = labels.float() if torch.is_tensor(labels) else torch.tensor(labels, dtype=torch.float32)
    logit = scores if torch.is_tensor(scores) else torch.tensor(scores, dtype=torch.float32)
    return F.binary_cross_entropy_with_logits(logit, target)


def step_accuracy(scores, labels):
    pred = (scores > 0).float() if torch.is_tensor(scores) else torch.tensor([s > 0 for s in scores], dtype=torch.float32)
    target = labels.float() if torch.is_tensor(labels) else torch.tensor(labels, dtype=torch.float32)
    return float((pred == target).float().mean())


class StepScorer:
    """Wrap a `score_texts` model so a completion can be scored as a list of steps."""

    def __init__(self, model, how="min"):
        self.model = model
        self.how = how

    def score_steps(self, steps):
        if not steps:
            return torch.zeros(0)
        return self.model.score_texts(list(steps))

    # [listing: score-completion]
    def score_completion(self, text, how=None):
        """Split, score each step, and aggregate. Empty text scores 0."""
        steps = split_steps(text)
        if not steps:
            return 0.0
        return aggregate(self.score_steps(steps), how or self.how)
    # [/listing]

    def score_completions(self, texts, how=None):
        return [self.score_completion(t, how=how) for t in texts]
