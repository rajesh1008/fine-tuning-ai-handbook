"""Download the small models and tokenisers the CPU labs use into the Hugging Face cache (run once, online)."""
from transformers import AutoTokenizer, AutoModelForCausalLM
for name in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]:
    AutoTokenizer.from_pretrained(name); AutoModelForCausalLM.from_pretrained(name)
    print("cached", name)
AutoTokenizer.from_pretrained("openai-community/gpt2"); print("cached openai-community/gpt2 (tokenizer)")
