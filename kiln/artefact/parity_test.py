"""Parity tests for a packaged adapter: unmerged vs merged, and QLoRA variants.

A LoRA merge into fp32 should agree with the unmerged forward to numerical
noise. A QLoRA merge that requantises the residual does not, and that gap is
the number this module is for.
MIT licence (c) Rajesh Ranjan Mahapatra.
"""
import torch


@torch.no_grad()
def logits_on(model, tok, text):
    model.eval()
    ids = tok(text, return_tensors="pt", add_special_tokens=False)
    return model(**ids).logits.float().cpu()


# [listing: compare]
def max_abs_diff(a, b, tok, text):
    """Maximum absolute logit difference of two models on one probe string."""
    return float((logits_on(a, tok, text) - logits_on(b, tok, text)).abs().max())


def compare(left, right, tok, text):
    """Logit gap and next-token agreement for a pair of models."""
    la, lb = logits_on(left, tok, text), logits_on(right, tok, text)
    gap = float((la - lb).abs().max())
    agree = float((la.argmax(-1) == lb.argmax(-1)).float().mean())
    return {"max_abs": gap, "argmax_agree": agree, "tokens": int(la.shape[1])}
# [/listing]
