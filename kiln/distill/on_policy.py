"""On-policy distillation: the student samples, the teacher grades every token.

This is the dense reverse-KL used by GKD (Agarwal et al., 2023), MiniLLM
(Gu et al., 2023) and the Thinking Machines write-up (Lu, 2025). It needs
teacher log-probabilities on the student's prefixes, so a sequence-only
API cannot drive it.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from kiln.wren import encode


@torch.no_grad()
def sample_continuations(model, prompts, n=32, temperature=1.0, ctx=None):
    """Decode a short continuation for each prompt. prompts is a list of strings."""
    ctx = ctx or model.c.ctx
    outs = []
    model.eval()
    for p in prompts:
        ids = encode(p)
        if len(ids) >= ctx - 2:
            ids = ids[-(ctx - 2):]
        x = torch.tensor([ids], dtype=torch.long)
        y = model.generate(x, n=n, cache=True, temperature=float(temperature))
        outs.append(y[0].tolist())
    return outs


def _pad(seqs, pad=0):
    m = max(len(s) for s in seqs)
    t = torch.full((len(seqs), m), pad, dtype=torch.long)
    mask = torch.zeros(len(seqs), m, dtype=torch.bool)
    for i, s in enumerate(seqs):
        t[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, :len(s)] = True
    return t, mask


# [listing: on-policy-step]
def on_policy_loss(student, teacher, seqs, prompt_lens, T=1.0):
    """Reverse KL on every next-token distribution of a student-sampled sequence."""
    ids, mask = _pad(seqs)
    s_log = student(ids)
    with torch.no_grad():
        t_log = teacher(ids)
    s, t = s_log[:, :-1], t_log[:, :-1]
    nxt = mask[:, 1:]
    for i, L in enumerate(prompt_lens):
        nxt[i, :max(0, L - 1)] = False
    # KL(student || teacher) at each graded position, mean over kept tokens.
    token_kl = F.kl_div((t / T).log_softmax(-1), (s / T).softmax(-1), reduction="none").sum(-1)
    kept = nxt & mask[:, 1:]
    return (T * T) * token_kl[kept].mean()
# [/listing]
