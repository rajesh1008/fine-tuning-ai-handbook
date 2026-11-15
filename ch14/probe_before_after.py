"""What changed in the model: answer log-probabilities, weight movement per layer, and forgetting."""
import torch, torch.nn.functional as F
from common import *
from kiln.wren import encode, evaluate
from kiln.corpus import train_val_ids
from kiln.speedrun import task
tr, te = task.split()
carry = [(a, b) for a, b in te if task.carry(a, b)][:200]
NAMES = [("base", "wren_ch05"), ("sft-clean", "wren_ch14_sft_clean"), ("sft-noisy", "wren_ch14_sft_noisy"), ("rl", "wren_ch14_rl")]

# [listing: answer-logprob]
@torch.no_grad()
def answer_logprob(m, p, c):
    ids = torch.tensor([encode(p + c)])
    logp = F.log_softmax(m(ids[:, :-1]), -1)[0]
    n = len(encode(p))
    return sum(logp[i - 1, ids[0, i]].item() for i in range(n, ids.shape[1]))
# [/listing]

def f(log):
    out = {}
    log(f"{'model':10s} {'logp right':>10s} {'logp dropped':>12s} {'P(right)/P(dropped)':>20s}")
    for name, ck in NAMES:
        m = load(ck)
        r = sum(answer_logprob(m, task.prompt(a, b), task.answer(a, b)) for a, b in carry) / len(carry)
        d = sum(answer_logprob(m, task.prompt(a, b), f"{a + b - 10}ml\n") for a, b in carry) / len(carry)
        log(f"{name:10s} {r:10.2f} {d:12.2f} {torch.tensor(r - d).exp().item():20.2f}"); out[name] = (r, d)
    return out
print("== probe =="); cached("probe", f)

def drift(log):
    base = load().state_dict(); out = {}
    for name, ck in NAMES[1:]:
        s = load(ck).state_dict(); row = []
        # [listing: drift]
        for k in ["emb.weight"] + [f"blocks.{i}" for i in range(4)]:
            keys = [x for x in base if x.startswith(k)]
            dw = sum((s[x] - base[x]).pow(2).sum() for x in keys).sqrt(); w = sum(base[x].pow(2).sum() for x in keys).sqrt()
            row.append(round((dw / w).item(), 4))
        # [/listing]
        out[name] = row
        log(f"{name:10s} " + "  ".join(f"{v:.4f}" for v in row))
    return out
print("== drift =="); print("relative change ||dW||/||W||: embedding, block0..block3"); cached("drift", drift)

def forget(log):
    _, va = train_val_ids(); out = {}
    for name, ck in NAMES:
        v = sum(evaluate(load(ck), va, n=16, seed=s) for s in range(4)) / 4
        log(f"{name:10s} Juniper notes val loss {v:.3f} nats/byte"); out[name] = v
    return out
print("== forgetting =="); cached("forgetting", forget)
