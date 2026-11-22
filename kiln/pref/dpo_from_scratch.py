"""Direct preference optimisation from first principles.

The functions take, or produce, sequence log-probabilities already summed over
completion tokens. They do not depend on Wren or on a particular tokeniser.
The sigmoid DPO loss here is the same expression as the `sigmoid` arm of
TRL 1.18.0's DPOTrainer (reverse KL, no label smoothing).
"""
import torch
import torch.nn.functional as F

from kiln.rl import completion_logprob, token_logprobs


# [listing: implicit-reward]
def implicit_rewards(policy_logp, ref_logp, beta):
    """r_hat(x, y) = beta * (log pi_theta(y|x) - log pi_ref(y|x))."""
    return beta * (policy_logp - ref_logp)
# [/listing]


# [listing: dpo-metrics]
def dpo_metrics(chosen_r, rejected_r, chosen_logp, rejected_logp):
    """Means the trainer should log on every step, including the two policy log-probs."""
    margin = chosen_r - rejected_r
    return {
        "chosen_reward": float(chosen_r.mean().detach()),
        "rejected_reward": float(rejected_r.mean().detach()),
        "margin": float(margin.mean().detach()),
        "accuracy": float((chosen_r > rejected_r).float().mean().detach()),
        "chosen_logp": float(chosen_logp.mean().detach()),
        "rejected_logp": float(rejected_logp.mean().detach()),
    }
# [/listing]


# [listing: dpo-loss]
def dpo_loss(chosen_logp, rejected_logp, ref_chosen, ref_rejected, beta):
    """Binary logistic loss on the implicit-reward margin, averaged over the batch."""
    chosen_r = implicit_rewards(chosen_logp, ref_chosen, beta)
    rejected_r = implicit_rewards(rejected_logp, ref_rejected, beta)
    loss = -F.logsigmoid(chosen_r - rejected_r).mean()
    stats = dpo_metrics(chosen_r, rejected_r, chosen_logp, rejected_logp)
    stats["loss"] = float(loss.detach())
    return loss, stats
# [/listing]


# [listing: trl-sigmoid]
def trl_sigmoid_dpo_loss(chosen_logratios, rejected_logratios, beta):
    """TRL 1.18.0 sigmoid arm: -logsigmoid(beta * (chosen_ratio - rejected_ratio))."""
    return -F.logsigmoid(beta * (chosen_logratios - rejected_logratios))
# [/listing]


# [listing: sequence-logprob]
def sequence_logprob(model, prompt_ids, reply_ids, eos=10):
    """Sum of token log-probs up to and including the first eos, plus the keep mask."""
    tok = token_logprobs(model, prompt_ids, reply_ids)
    total, keep, length = completion_logprob(reply_ids, tok, eos=eos)
    return total, keep, length
# [/listing]


def pair_logps(policy, ref, prompt_ids, chosen_ids, rejected_ids, eos=10, freeze_ref=True):
    """Sequence log-probs of both replies under the policy and under the reference.

    When `freeze_ref` is True, the reference is run under `torch.no_grad()`.
    When it is False and `ref` is the policy itself, the implicit rewards are
    identically zero and the loss has no useful gradient. That is the injected
    failure in the Chapter 28 lab, not a supported training mode.
    """
    chosen_lp, chosen_keep, chosen_len = sequence_logprob(policy, prompt_ids, chosen_ids, eos=eos)
    rejected_lp, rejected_keep, rejected_len = sequence_logprob(policy, prompt_ids, rejected_ids, eos=eos)
    if freeze_ref:
        with torch.no_grad():
            ref_chosen, _, _ = sequence_logprob(ref, prompt_ids, chosen_ids, eos=eos)
            ref_rejected, _, _ = sequence_logprob(ref, prompt_ids, rejected_ids, eos=eos)
        ref_chosen = ref_chosen.detach()
        ref_rejected = ref_rejected.detach()
    else:
        ref_chosen, _, _ = sequence_logprob(ref, prompt_ids, chosen_ids, eos=eos)
        ref_rejected, _, _ = sequence_logprob(ref, prompt_ids, rejected_ids, eos=eos)
    return {
        "chosen_logp": chosen_lp,
        "rejected_logp": rejected_lp,
        "ref_chosen": ref_chosen,
        "ref_rejected": ref_rejected,
        "chosen_keep": chosen_keep,
        "rejected_keep": rejected_keep,
        "chosen_len": chosen_len,
        "rejected_len": rejected_len,
    }


def pack_pairs(rows, prompt_fn, cap, eos=10, pad=0):
    """Pad a batch of preference rows into prompt, chosen and rejected id tensors.

    `prompt_fn(messages)` must return a long tensor of shape (batch, prompt_len).
    Each reply is truncated to `cap` bytes, decoded so the cut is on a character
    boundary, then terminated with `eos`. Padding after that token is ignored
    by `sequence_logprob`.
    """
    messages = [r["message"] for r in rows]
    prompts = prompt_fn(messages)

    def encode(text):
        raw = text.encode("utf-8")[:cap]
        text = raw.decode("utf-8", "ignore").rstrip()
        return list(text.encode("utf-8")) + [eos]

    chosen = [encode(r["chosen"]) for r in rows]
    rejected = [encode(r["rejected"]) for r in rows]

    def pad_seqs(seqs):
        width = max(len(s) for s in seqs)
        out = torch.full((len(seqs), width), pad, dtype=torch.long)
        for i, seq in enumerate(seqs):
            out[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        return out

    return prompts, pad_seqs(chosen), pad_seqs(rejected)
