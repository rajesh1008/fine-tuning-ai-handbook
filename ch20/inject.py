"""Deliberate failure: checkpoint the embedding only, then trust a budget that
assumes every transformer block was checkpointed."""
from common import *
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


# [listing: wrong-ckpt]
class CkptOne(nn.Module):
    """Wrap a single module in gradient checkpointing, leaving the rest eager."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, *args, **kwargs):
        def fn(*a):
            return self.inner(*a, **kwargs) if kwargs else self.inner(*a)
        return checkpoint(fn, *args, use_reentrant=False)
# [/listing]


def run_wrong(log):
    torch.manual_seed(0)
    model, tok = clone_base()
    batch = synthetic_batch(tok, 4, 192)
    # Honest baselines on a fresh copy, so autograd graphs do not overlap.
    loss_f, led_f, _, _ = measure_step(clone_base()[0], tok, batch, checkpoint=False)
    loss_c, led_c, _, _ = measure_step(clone_base()[0], tok, batch, checkpoint=True)
    # The injection: only embed_in is wrapped. Blocks still save everything.
    model.gpt_neox.embed_in = CkptOne(model.gpt_neox.embed_in)
    if hasattr(model, "config"):
        model.config.use_cache = False
    led = SavedLedger(model, SPEC.hidden, SPEC.heads, SPEC.vocab)
    model.train()
    with torch.autograd.graph.saved_tensors_hooks(led.pack, led.unpack):
        loss, _ = __import__("kiln.train.hparams", fromlist=["token_losses"]).token_losses(model, batch)
        mean = (loss * batch["completion_mask"][:, 1:].float()).sum()
        mean = mean / batch["completion_mask"][:, 1:].float().sum().clamp(min=1)
    mean.backward()
    wrong = led.as_dict()
    log(f"full  saved {led_f['bytes']/MI:.3f} MiB  loss {loss_f:.4f}")
    log(f"honest ckpt  saved {led_c['bytes']/MI:.3f} MiB  loss {loss_c:.4f}")
    log(f"wrong ckpt (embed_in only)  saved {wrong['bytes']/MI:.3f} MiB  loss {float(mean.detach()):.4f}")
    # A planner who believed the wrap would use the honest-ckpt prediction.
    pred_ckpt = for_model(SPEC, seq=192, batch=4, param_dtype="fp32", checkpointing=True,
                          flash=False, fused_ce=False, overhead=0.0)["bytes"]["activations"]
    pred_full = for_model(SPEC, seq=192, batch=4, param_dtype="fp32", checkpointing=False,
                          flash=False, fused_ce=False, overhead=0.0)["bytes"]["activations"]
    log(f"budget ckpt {pred_ckpt/MI:.3f} MiB  budget full {pred_full/MI:.3f} MiB")
    log(f"wrong vs honest-ckpt ratio {wrong['bytes']/max(1,led_c['bytes']):.3f}")
    log(f"wrong vs full ratio {wrong['bytes']/max(1,led_f['bytes']):.3f}")
    # Bonus: a 70B bill that "forgets" the optimiser, a second form of the same
    # optimism, computed rather than trained.
    honest = for_model(LLAMA_70B, seq=2048, batch=1, param_dtype="bf16", mixed=True,
                       checkpointing=True, flash=True, fused_ce=True, vocab=0, overhead=0.10)
    forgot = for_model(LLAMA_70B, seq=2048, batch=1, param_dtype="bf16", mixed=True,
                       checkpointing=True, flash=True, fused_ce=True, vocab=0, overhead=0.10,
                       forget_optimizer=True)
    log(f"70B honest {honest['gib']['total']:.2f} GiB  (opt {honest['gib']['optimiser']:.2f})")
    log(f"70B forgot optimiser {forgot['gib']['total']:.2f} GiB  (opt {forgot['gib']['optimiser']:.2f})")
    log(f"70B undershoot {honest['gib']['total']-forgot['gib']['total']:.2f} GiB")
    return dict(full=led_f["bytes"], honest=led_c["bytes"], wrong=wrong["bytes"],
                pred_ckpt=pred_ckpt, pred_full=pred_full,
                env70=dict(honest=honest["gib"]["total"], forgot=forgot["gib"]["total"],
                           opt=honest["gib"]["optimiser"]))


def main():
    cached("inject", lambda log: (log("== inject ==") or True) and run_wrong(log))


if __name__ == "__main__":
    main()
