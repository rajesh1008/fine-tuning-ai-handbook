"""Supervised fine-tuning with TRL's SFTTrainer, wrapped for the book's CPU-first labs.

kiln tokenises prompt/completion pairs itself so that every lab can see (and break) the
completion mask and the end-of-turn token. Everything else is stock TRL.
MIT licence (c) Rajesh Ranjan Mahapatra.
"""
import time, torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

# [listing: tokenise]
def tokenise(tok, msgs, keep_eos=True):
    """Return input_ids and a completion_mask (1 = graded) for one conversation."""
    prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=False)
    full = tok.apply_chat_template(msgs, tokenize=False).rstrip("\n")
    assert full.startswith(prompt), "template is not prefix-stable"
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    c = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
    if not keep_eos: c = [t for t in c if t != tok.eos_token_id]
    return {"input_ids": p + c, "completion_mask": [0] * len(p) + [1] * len(c)}
# [/listing]

def dataset(tok, convs, keep_eos=True):
    return Dataset.from_list([tokenise(tok, m, keep_eos) for m in convs])

# [listing: config]
def config(out, **over):
    base = dict(output_dir=out, max_steps=60, disable_tqdm=True, per_device_train_batch_size=4,
                gradient_accumulation_steps=2,
                learning_rate=1e-3, lr_scheduler_type="cosine", warmup_steps=6,
                weight_decay=0.0, max_grad_norm=1.0, optim="adamw_torch",
                completion_only_loss=True, max_length=192, logging_steps=8,
                save_strategy="no", report_to="none", seed=0, data_seed=0,
                use_cpu=True, bf16=False, dataloader_num_workers=0)
    base.update(over)
    return SFTConfig(**base)
# [/listing]

# [listing: freeze]
def freeze_all_but_top(model, k):
    """Partial freezing: train only the last k decoder blocks and the final norm."""
    body = model.base_model                      # .model for Llama/Qwen, .gpt_neox for Pythia
    norm = getattr(body, "norm", None) or body.final_layer_norm
    for p in model.parameters(): p.requires_grad = False
    for p in [*body.layers[-k:].parameters(), *norm.parameters()]: p.requires_grad = True
    return model
# [/listing]

def trainable(model):
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return n, n / sum(p.numel() for p in model.parameters())

# [listing: template]
TEMPLATE = ("{% for m in messages %}{{ '<|' + m['role'] + '|>\n' + m['content'] }}"
            "{% if m['role'] == 'assistant' %}{{ eos_token }}{% endif %}{{ '\n' }}{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>\n{% endif %}")
# [/listing]

def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.chat_template is None: tok.chat_template = TEMPLATE      # base models ship without one
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    return model, tok

# [listing: train]
def train(model, tok, ds, cfg, peft_config=None, callbacks=None):
    tr = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok,
                    peft_config=peft_config, callbacks=callbacks)
    t0 = time.time(); tr.train()
    hist = [(h["step"], h["loss"]) for h in tr.state.log_history if "loss" in h]
    return tr.model, hist, time.time() - t0
# [/listing]

# [listing: generate]
@torch.no_grad()
def generate(model, tok, convs, max_new=72, bs=16):
    tok.padding_side = "left"; model.eval(); outs = []
    for i in range(0, len(convs), bs):
        texts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in convs[i:i + bs]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        outs += [(tok.decode(g, skip_special_tokens=True), int((g != tok.pad_token_id).sum()),
                  bool((g == tok.eos_token_id).any())) for g in new]
    return outs                                       # (text, new tokens, stopped)
# [/listing]
