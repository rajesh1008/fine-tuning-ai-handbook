"""Chapter 11 failure injection, second setting: Qwen2.5 with pad_token = <|im_end|> and labels
masked by token id. Every closing marker vanishes from the trained text."""
import os, sys, warnings
os.environ.setdefault("HF_HUB_OFFLINE", "1"); warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import transformers; transformers.logging.set_verbosity_error()
from transformers import AutoTokenizer
from kiln.templates.render import render_with_spans
from kiln.templates.mask_check import labels_from_spans, check, IGNORE
from convs import conversations

qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
convs = conversations(200, system="You are the front desk assistant for Juniper Veterinary Group.")
print("== inject ==")
# [listing: inject]
pad = qwen.convert_tokens_to_ids("<|im_end|>")            # the tutorial line: pad_token = eos_token
for by_id in (False, True):
    ok = ends = 0
    for c in convs:
        text, spans = render_with_spans(c); ids, labels = labels_from_spans(qwen, text, spans)
        if by_id: labels = [IGNORE if l == pad else l for l in labels]
        ok += check(qwen, ids, labels, [text[s:e] for s, e in spans])[0]
        ends += sum(l == pad for l in labels)
    print(f"mask by id {str(by_id):5s}: decoded check passes {ok}/200, trained end markers {ends}")
# [/listing]
