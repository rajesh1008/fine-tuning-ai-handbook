"""A ChatML renderer written as a Jinja template, plus a renderer that also returns
the character spans of every assistant reply, which is what loss masks are built from."""
from jinja2 import Environment

# [listing: chatml]
CHATML = Environment(trim_blocks=False, lstrip_blocks=False).from_string(
    "{% for m in messages %}"
    "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")

def render(messages, add_generation_prompt=False):
    return CHATML.render(messages=messages, add_generation_prompt=add_generation_prompt)
# [/listing]

# [listing: spans]
def render_with_spans(messages):
    """Render ChatML and return (text, spans): one (start, end) per assistant turn, covering the
    reply and its closing <|im_end|>, so the model is trained to stop as well as to answer."""
    out, spans = "", []
    for m in messages:
        out += f"<|im_start|>{m['role']}\n"
        if m["role"] == "assistant":
            s = len(out); out += m["content"] + "<|im_end|>"; spans.append((s, len(out))); out += "\n"
        else:
            out += m["content"] + "<|im_end|>\n"
    return out, spans
# [/listing]
