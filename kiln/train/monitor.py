"""Inspect a training run for the six failures Chapter 21 catalogues.

A run is a plain dict. The helpers only read the keys they need, so a short
loop can call `inspect` after every step, and a finished lab can call it once
on the whole history. Nothing here trains a model or touches a GPU.
MIT licence (c) Rajesh Ranjan Mahapatra.
"""
import math
from dataclasses import dataclass, field


KINDS = (
    "nan",
    "exploding_accum",
    "loss_spike",
    "dead_adapter",
    "template_mismatch",
    "label_leakage",
)


@dataclass
class Alert:
    kind: str
    step: int
    message: str
    details: dict = field(default_factory=dict)

    def line(self):
        return f"{self.kind}  step {self.step}  {self.message}"


def _hist(run):
    return list(run.get("hist") or [])


def _finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _nan(run):
    for h in _hist(run):
        loss, grad = h.get("loss"), h.get("grad")
        if not _finite(loss) or (grad is not None and not _finite(grad)):
            which = "loss" if not _finite(loss) else "grad"
            return [Alert("nan", int(h.get("step", 0)),
                          f"non-finite {which} at step {h.get('step')}",
                          {"loss": loss, "grad": grad})]
    return []


def _exploding(run, factor=1.15):
    """Flag a first logged loss that is larger than a uniform-token baseline.

    A pretrained model should come in *below* log(vocab). The Chapter 16
    accumulation bug (and the one in this lab) logs the *sum* of micro-batch
    means and lands well above that line.
    """
    vocab = int(run.get("vocab_size") or 0)
    if vocab <= 1:
        return []
    ceiling = factor * math.log(vocab)
    for h in _hist(run):
        if not _finite(h.get("loss")):
            continue
        loss = float(h["loss"])
        if loss > ceiling:
            return [Alert("exploding_accum", int(h.get("step", 0)),
                          f"first finite loss {loss:.3f} > {factor:g} * log(vocab) "
                          f"= {ceiling:.3f}",
                          {"loss": loss, "ceiling": ceiling, "vocab_size": vocab,
                           "accum": run.get("accum")})]
        return []
    return []


def _spikes(run, factor=2.5, window=5, warmup=3):
    """Flag a step whose loss jumps by `factor` over the recent median."""
    alerts, prev = [], []
    for h in _hist(run):
        step, loss = int(h.get("step", 0)), h.get("loss")
        if not _finite(loss):
            continue
        loss = float(loss)
        if step > warmup and len(prev) >= 2:
            recent = prev[-window:]
            mid = sorted(recent)[len(recent) // 2]
            if mid > 0 and loss > factor * mid:
                alerts.append(Alert("loss_spike", step,
                                    f"loss {loss:.3f} is {loss / mid:.2f}x the "
                                    f"recent median {mid:.3f}",
                                    {"loss": loss, "median": mid,
                                     "ratio": loss / mid, "factor": factor}))
        prev.append(loss)
    return alerts


def _dead(run, eps=1e-8):
    if not run.get("peft"):
        return []
    delta = run.get("adapter_delta")
    gmax = run.get("adapter_grad_max")
    if delta is None and gmax is None:
        return []
    dead_delta = delta is not None and _finite(delta) and abs(float(delta)) <= eps
    dead_grad = gmax is not None and _finite(gmax) and abs(float(gmax)) <= eps
    if dead_delta or dead_grad:
        step = int((_hist(run) or [{"step": 0}])[-1].get("step", 0))
        return [Alert("dead_adapter", step,
                      f"adapter did not move (L2 delta {delta}, "
                      f"max grad {gmax})",
                      {"adapter_delta": delta, "adapter_grad_max": gmax})]
    return []


def _templates(run):
    train, infer = run.get("train_template"), run.get("infer_template")
    if train is None or infer is None:
        return []
    if train != infer:
        return [Alert("template_mismatch", 0,
                      "train and infer chat templates differ",
                      {"train_hash": hash(train) & 0xFFFFFFFF,
                       "infer_hash": hash(infer) & 0xFFFFFFFF})]
    return []


def _leakage(run, eps=1e-12):
    frac = run.get("overlap_frac")
    if frac is None:
        return []
    if float(frac) > eps:
        return [Alert("label_leakage", 0,
                      f"held-out split overlaps the train set "
                      f"({run.get('overlap_n', '?')} rows, {float(frac):.3f})",
                      {"overlap_frac": float(frac),
                       "overlap_n": run.get("overlap_n")})]
    return []


# [listing: inspect]
def inspect(run, spike_factor=2.5, spike_window=5, spike_warmup=3,
            accum_factor=1.15, dead_eps=1e-8):
    """Return a list of Alerts for the six failures this chapter names."""
    alerts = []
    alerts += _nan(run)
    alerts += _exploding(run, factor=accum_factor)
    alerts += _spikes(run, factor=spike_factor, window=spike_window,
                      warmup=spike_warmup)
    alerts += _dead(run, eps=dead_eps)
    alerts += _templates(run)
    alerts += _leakage(run)
    return alerts
# [/listing]


def kinds_fired(alerts):
    return [a.kind for a in alerts]
