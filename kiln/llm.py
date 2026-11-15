"""Run a small open-weights model locally on CPU (offline if it is cached).

Used in Part I to get real, if small-scale, numbers: label scoring by
log-probability and short greedy generations."""
import os, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoModelForCausalLM, AutoTokenizer
DEFAULT = "Qwen/Qwen2.5-0.5B-Instruct"

def load(name=DEFAULT):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    return tok, model.eval()

@torch.no_grad()
def label_logprobs(tok, model, system, user, labels):
    """Sum of log-probs of each label continuation after the chat-formatted prompt."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, return_tensors="pt").input_ids
    out = model(p_ids, use_cache=True)
    scores = {}
    for lab in labels:
        l_ids = tok(lab, add_special_tokens=False, return_tensors="pt").input_ids
        logits = model(l_ids, past_key_values=_copy(out.past_key_values)).logits if l_ids.shape[1] > 1 else None
        lp = out.logits[0, -1].log_softmax(-1)[l_ids[0, 0]].item()
        if logits is not None:
            lps = logits[0, :-1].log_softmax(-1)
            lp += sum(lps[i, l_ids[0, i + 1]].item() for i in range(l_ids.shape[1] - 1))
        scores[lab] = lp
    return scores

def _copy(pkv):
    import copy
    return copy.deepcopy(pkv)

@torch.no_grad()
def generate(tok, model, system, user, max_new_tokens=60):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
    out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
