"""Chapter 11: one Juniper conversation through nine real chat templates, and the checks that catch
the usual surprises: injected system prompts and dates, doubled BOS tokens, response headers that
do not survive tokenisation in context, and templates that rewrite earlier turns."""
import os, warnings, datetime
os.environ.setdefault("HF_HUB_OFFLINE", "1"); warnings.filterwarnings("ignore")
import transformers; transformers.logging.set_verbosity_error()
from transformers import AutoTokenizer

MODELS = {"Qwen2.5-0.5B-Instruct": "Qwen/Qwen2.5-0.5B-Instruct", "Qwen3-0.6B": "Qwen/Qwen3-0.6B",
          "SmolLM3-3B": "HuggingFaceTB/SmolLM3-3B", "Olmo-3-7B-Instruct": "allenai/Olmo-3-7B-Instruct",
          "Phi-4-mini-instruct": "microsoft/Phi-4-mini-instruct", "gpt-oss-20b": "openai/gpt-oss-20b",
          "Mistral-7B-Instruct-v0.3": "mistralai/Mistral-7B-Instruct-v0.3",
          "Llama-3.2-1B-Instruct": "unsloth/Llama-3.2-1B-Instruct", "gemma-3-1b-it": "unsloth/gemma-3-1b-it"}
CONV = [{"role": "user", "content": "My cat has been sick twice today."},
        {"role": "assistant", "content": "URGENT. We will book you in today."}]
TODAY = [datetime.date.today().strftime(f) for f in ("%d %B %Y", "%Y-%m-%d", "%d %b %Y")]

# [listing: template-audit]
def audit(tok):
    text = tok.apply_chat_template(CONV, tokenize=False)
    with_special = tok(text)["input_ids"]; without = tok(text, add_special_tokens=False)["input_ids"]
    content = sum(len(tok(m["content"], add_special_tokens=False)["input_ids"]) for m in CONV)
    prompt = tok.apply_chat_template(CONV[:1], tokenize=False, add_generation_prompt=True)
    # what separates the client's text from the reply: the end of the user turn plus the assistant header
    u_end = text.index(CONV[0]["content"]) + len(CONV[0]["content"]); hdr = text[u_end:text.index(CONV[1]["content"])]
    hdr_ids = tok(hdr, add_special_tokens=False)["input_ids"]
    found = any(without[i:i + len(hdr_ids)] == hdr_ids for i in range(len(without))) if hdr_ids else False
    return {"tokens": len(without), "overhead": len(without) - content,
            "default_system": "system" in text.lower(),          # we supplied no system message
            "date": any(d in text for d in TODAY),
            "double_bos": len(with_special) > len(without) and tok.bos_token and text.startswith(tok.bos_token),
            "gen_tag": "{% generation" in (tok.chat_template or ""),
            "prompt_is_prefix": text.startswith(prompt), "header_found": found, "header": hdr}
# [/listing]

if __name__ == "__main__":
    print("== audit ==")
    print(f"{'model':26s}{'tokens':>7s}{'overhead':>9s}  system  date  2xBOS  gen-tag  prefix  separator found in context")
    for name, repo in MODELS.items():
        a = audit(AutoTokenizer.from_pretrained(repo))
        yn = lambda b: "yes" if b else "no"
        print(f"{name:26s}{a['tokens']:7d}{a['overhead']:9d}  {yn(a['default_system']):6s}  {yn(a['date']):4s}  {yn(a['double_bos']):5s}"
              f"  {yn(a['gen_tag']):7s}  {yn(a['prompt_is_prefix']):6s}  {yn(a['header_found'])}  {a['header']!r}")
