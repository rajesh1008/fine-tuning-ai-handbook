"""Chapter 11, Try it yourself: (1) a one-character template drift between training and serving,
(2) the assistant mask from a template that has generation tags (SmolLM3), (3) truncation that cuts
the end-of-reply token off long conversations."""
import os, sys, warnings
os.environ.setdefault("HF_HUB_OFFLINE", "1"); warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import transformers; transformers.logging.set_verbosity_error()
from transformers import AutoTokenizer
from kiln.templates.render import render, render_with_spans
from kiln.templates.mask_check import labels_from_spans, IGNORE
from convs import conversations

SYS = "You are the front desk assistant for Juniper Veterinary Group."
convs = conversations(200, system=SYS)
qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

print("== try1-drift ==")
# [listing: drift]
p = render(convs[1][:2], add_generation_prompt=True)
trained, served = qwen(p)["input_ids"], qwen(p.rstrip("\n"))["input_ids"]
print("prompt tokens trained/served:", len(trained), len(served), "| last token trained", repr(qwen.decode(trained[-1:])),
      "served", repr(qwen.decode(served[-1:])))
# [/listing]

print("== try2-gen-tags ==")
smol = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B")
# [listing: gen-tags]
enc = smol.apply_chat_template(convs[3], tokenize=True, return_dict=True, return_assistant_tokens_mask=True)
m = enc["assistant_masks"]; got = smol.decode([i for i, k in zip(enc["input_ids"], m) if k])
print(f"SmolLM3 assistant mask trains {sum(m)} of {len(m)} tokens: {got!r}")
# [/listing]

print("== try3-truncation ==")
# [listing: truncation]
for max_len in (512, 128, 96, 64):
    lost = 0
    for c in convs:
        text, spans = render_with_spans(c)
        ids, labels = labels_from_spans(qwen, text, spans)
        ids, labels = ids[:max_len], labels[:max_len]
        end = qwen.convert_tokens_to_ids("<|im_end|>")
        lost += not any(i == end and l != IGNORE for i, l in zip(ids, labels))
    print(f"max_length {max_len:4d}: conversations with no trained <|im_end|> left {lost:3d} of {len(convs)}")
# [/listing]
