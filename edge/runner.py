"""A teaching local runner that reads an Ollama-shaped Modelfile.

Ollama is not installed on this box. The file format is the one a later
Ollama import would keep. Generation uses PyTorch or ONNX Runtime on CPU.
"""
from __future__ import annotations
from pathlib import Path
import time
from kiln import scribe


def parse_modelfile(path):
    """Parse a small subset of Ollama Modelfile syntax."""
    rec = {"from": None, "template": None, "system": None, "parameters": {}, "path": str(path)}
    lines = Path(path).read_text().splitlines()
    i, n = 0, len(lines)
    while i < n:
        raw = lines[i]
        s = raw.strip()
        i += 1
        if not s or s.startswith("#"):
            continue
        key, _, rest = s.partition(" ")
        key = key.upper()
        rest = rest.strip()
        if rest.startswith('"""'):
            buf = [rest[3:]]
            if rest.endswith('"""') and len(rest) > 3:
                buf = [rest[3:-3]]
            else:
                while i < n:
                    if lines[i].strip().endswith('"""'):
                        buf.append(lines[i].rsplit('"""', 1)[0])
                        i += 1
                        break
                    buf.append(lines[i])
                    i += 1
            rest = "\n".join(buf).strip()
        if key == "FROM":
            rec["from"] = rest
        elif key == "TEMPLATE":
            rec["template"] = rest
        elif key == "SYSTEM":
            rec["system"] = rest
        elif key == "PARAMETER":
            name, _, val = rest.partition(" ")
            rec["parameters"][name.strip()] = val.strip()
    return rec


# [listing: apply-template]
def apply_template(spec, tok, user_text):
    """Build prompt ids. A missing TEMPLATE is the injected failure."""
    system = spec.get("system") or scribe.SYSTEM
    if spec.get("template") in (None, "", "none"):
        # Raw user text, no chat template. The weights are unchanged.
        return tok(user_text, add_special_tokens=False).input_ids, user_text
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": user_text}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return tok(text, add_special_tokens=False).input_ids, text
# [/listing]


class LocalRunner:
    def __init__(self, spec, generate_fn, tok):
        self.spec, self.generate_fn, self.tok = spec, generate_fn, tok
        self.max_new = int(spec.get("parameters", {}).get("num_predict") or 72)

    def generate(self, user_text):
        ids, prompt = apply_template(self.spec, self.tok, user_text)
        t0 = time.perf_counter()
        text, n_new, stopped, stats = self.generate_fn(ids, self.max_new)
        wall = time.perf_counter() - t0
        return {
            "text": text, "n_new": n_new, "stopped": stopped, "prompt": prompt,
            "wall_s": wall, "stats": stats or {}, "template": self.spec.get("template"),
        }
