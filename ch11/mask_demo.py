"""Chapter 11: our ChatML template against Qwen2.5's own, response-only labels from character spans,
the template's own assistant mask, and what Qwen3's template does to earlier reasoning."""
import os, sys, warnings
os.environ.setdefault("HF_HUB_OFFLINE", "1"); warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import transformers; transformers.logging.set_verbosity_error()
from transformers import AutoTokenizer
from kiln.templates.render import render, render_with_spans
from kiln.templates.mask_check import labels_from_spans, check, IGNORE
from convs import conversations

qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
SYS = "You are the front desk assistant for Juniper Veterinary Group."

# [listing: template-match]
print("== template-match ==")
for system in (SYS, None):
    cs = conversations(200, system=system)
    same = sum(render(c) == qwen.apply_chat_template(c, tokenize=False) for c in cs)
    print(f"system message {'given' if system else 'absent'}: our ChatML == Qwen2.5 template for {same}/200")
# [/listing]

# [listing: mask-run]
print("== masks ==")
cs = conversations(200, system=SYS); passed = trained = total = agree = 0
for c in cs:
    text, spans = render_with_spans(c)
    ids, labels = labels_from_spans(qwen, text, spans)
    ok, _ = check(qwen, ids, labels, [text[a:b] for a, b in spans]); passed += ok
    trained += sum(l != IGNORE for l in labels); total += len(ids)
    ref = qwen.apply_chat_template(c, tokenize=True, return_dict=True, return_assistant_tokens_mask=True)
    agree += sum(ref["assistant_masks"])
print(f"decoded trained tokens equal the assistant replies + <|im_end|>: {passed}/200")
print(f"tokens trained: {trained} of {total} ({trained / total:.1%}); full-sequence loss would train all {total}")
print(f"tokens the template's own assistant mask would train: {agree} (the Qwen2.5 template has no generation tags)")
# [/listing]

# [listing: qwen3-history]
print("== qwen3-history ==")
q3 = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
turns = [{"role": "user", "content": "My 4kg cat ate a lily leaf. What should I do?"},
         {"role": "assistant", "content": "<think>\nLilies are toxic to cats; any exposure is an emergency.\n</think>\n\nPlease call the emergency line now."},
         {"role": "user", "content": "She seems fine though."},
         {"role": "assistant", "content": "<think>\nKidney damage can appear later; still urgent.\n</think>\n\nShe still needs to be seen tonight."}]
full = q3.apply_chat_template(turns, tokenize=False)
print("reasoning blocks kept in the rendered conversation:", full.count("<think>\n") - full.count("<think>\n\n</think>"), "of 2")
print("first reply's reasoning present:", "Lilies are toxic" in full, "| last reply's reasoning present:", "Kidney damage" in full)
# [/listing]

