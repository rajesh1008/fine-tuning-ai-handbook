"""Three variations on the default DPO run: length-normalised log-probs, a tighter
learning rate, and training with the length-pad pairs left in.
"""
import torch

from common import (
    BATCH, BETA, EPOCHS, EOS, LR, REPLY_CAP, SEED, SFT_NAME, cached, clean_pairs,
    load_pairs, prompt_ids, unique_prompts,
)
from dpo_tone import train_dpo
from kiln.pref import dpo_loss, pack_pairs, pair_logps, sequence_logprob
from kiln.pref.dpo_from_scratch import implicit_rewards
import torch.nn.functional as F


# --- length-normalised DPO: divide each sequence log-prob by its token count ---

def _norm_loss(logs, beta):
    c = logs["chosen_logp"] / logs["chosen_len"].clamp(min=1)
    r = logs["rejected_logp"] / logs["rejected_len"].clamp(min=1)
    rc = logs["ref_chosen"] / logs["chosen_len"].clamp(min=1)
    rr = logs["ref_rejected"] / logs["rejected_len"].clamp(min=1)
    return dpo_loss(c, r, rc, rr, beta)


def train_normalised(log):
    """Same as the default run, but the loss uses mean token log-probs."""
    # Reuse the training loop by monkey-patching pair log-probs into averages
    # inside a thin wrapper around dpo_step.
    from dpo_tone import dpo_step as original_step
    import dpo_tone as dt

    def step(policy, ref, batch, opt, beta, freeze_ref=True):
        prompts, chosen, rejected = pack_pairs(batch, prompt_ids, REPLY_CAP, eos=EOS)
        logs = pair_logps(policy, ref, prompts, chosen, rejected, eos=EOS, freeze_ref=freeze_ref)
        loss, stats = _norm_loss(logs, beta)
        opt.zero_grad(); loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        stats["grad"] = float(grad)
        stats["chosen_len"] = float(logs["chosen_len"].float().mean())
        stats["rejected_len"] = float(logs["rejected_len"].float().mean())
        return stats

    dt.dpo_step = step
    try:
        train = clean_pairs("train")
        test = unique_prompts("test")
        return train_dpo(log, SFT_NAME, train, test, BETA, LR, EPOCHS, BATCH,
                         "wren_ch28_dpo_avglen", tag="avglen", eval_every=2,
                         freeze_ref=True, seed=SEED)
    finally:
        dt.dpo_step = original_step


def main():
    cached("try_avglen", train_normalised, ckpt="wren_ch28_dpo_avglen")

    def run_low_lr(log):
        train = clean_pairs("train")
        test = unique_prompts("test")
        return train_dpo(log, SFT_NAME, train, test, BETA, 3e-5, EPOCHS, BATCH,
                         "wren_ch28_dpo_lr3e5", tag="lr3e5", eval_every=2,
                         freeze_ref=True, seed=SEED)
    cached("try_lr3e5", run_low_lr, ckpt="wren_ch28_dpo_lr3e5")

    def run_with_length(log):
        # Include the Chapter 26 length-kind pairs, the ones the reward model failed.
        from common import MAIN_KINDS
        train = load_pairs(split="train", kind_in=tuple(list(MAIN_KINDS) + ["length"]))
        test = unique_prompts("test")
        log(f"with-length train {len(train)}  of which length "
            f"{sum(1 for r in train if r['kind']=='length')}")
        return train_dpo(log, SFT_NAME, train, test, BETA, LR, EPOCHS, BATCH,
                         "wren_ch28_dpo_withlen", tag="withlen", eval_every=2,
                         freeze_ref=True, seed=SEED)
    cached("try_withlen", run_with_length, ckpt="wren_ch28_dpo_withlen")


if __name__ == "__main__":
    main()
