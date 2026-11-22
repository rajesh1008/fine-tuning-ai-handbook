"""Gateway in front of the multi-LoRA engine: route by model name, optional cache."""
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional


class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    max_tokens: Optional[int] = 72
    stream: Optional[bool] = False
    temperature: Optional[float] = 0.0


def user_text(messages):
    return "\n".join(m.content if hasattr(m, "content") else m["content"]
                     for m in messages if (m.role if hasattr(m, "role") else m["role"]) == "user")


def build_gateway(engine, bank, cache=None, structured=False):
    app = FastAPI()
    tok = bank.tok

    def ids_for(adapter, messages):
        bank.set_adapter(adapter)
        raw = [m.model_dump() if hasattr(m, "model_dump") else m for m in messages]
        text = tok.apply_chat_template(raw, add_generation_prompt=True, tokenize=False)
        return tok(text, add_special_tokens=False).input_ids, text

    @app.get("/health")
    def health():
        return {"adapters": bank.names(), "active": bank.active, "n": bank.n_adapters()}

    @app.post("/v1/chat/completions")
    def chat(req: ChatRequest):
        if req.model not in bank.adapters:
            return {"error": f"unknown model {req.model}", "choices": []}
        prompt = user_text(req.messages)
        if cache is not None:
            hit = cache.lookup(req.model, prompt)
            if hit is not None:
                return {
                    "id": "cache-hit",
                    "object": "chat.completion",
                    "model": req.model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": hit["text"]},
                                 "finish_reason": "stop"}],
                    "usage": hit.get("usage") or {},
                    "cached": True,
                }
        input_ids, _ = ids_for(req.model, req.messages)
        new_ids, stopped, stats = engine.generate(req.model, input_ids, max_new=req.max_tokens or 72)
        text = tok.decode(new_ids, skip_special_tokens=True)
        if structured and req.model.endswith("scribe"):
            # teaching "structured output": require four SOAP lines or mark the payload
            ok = all(tag in text for tag in ("S:", "O:", "A:", "P:"))
            payload = {"ok": ok, "text": text}
            text_out = text  # keep text for clients; flag in usage
        else:
            payload = None
            text_out = text
        usage = {
            "prompt_tokens": len(input_ids),
            "completion_tokens": len(new_ids),
            "total_tokens": len(input_ids) + len(new_ids),
            "structured_ok": None if payload is None else payload["ok"],
        }
        if cache is not None:
            cache.store_response(req.model, prompt, text_out, usage)
        return {
            "id": "cmpl-ch59",
            "object": "chat.completion",
            "model": req.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text_out},
                         "finish_reason": "stop" if stopped else "length"}],
            "usage": usage,
            "cached": False,
        }

    return app
