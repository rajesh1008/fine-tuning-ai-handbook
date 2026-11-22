"""OpenAI-compatible FastAPI wrapper around the teaching engine."""
from __future__ import annotations
import json, time, uuid
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    max_tokens: int = 72
    stream: bool = False
    temperature: float = 0.0

class CompletionRequest(BaseModel):
    model: str
    prompt: str
    max_tokens: int = 72
    stream: bool = False
    temperature: float = 0.0


def build_app(engine, default_model="juno-scribe"):
    app = FastAPI(title="Juniper teaching server")
    app.state.engine = engine
    app.state.default_model = default_model

    def _generate_from_ids(input_ids, max_tokens):
        from .engine import generate_kv
        new_ids, stopped, stats = generate_kv(engine, input_ids, max_new=max_tokens)
        text = engine.tok.decode(new_ids, skip_special_tokens=True)
        return text, new_ids, stopped, stats

    def _messages_to_ids(messages):
        conv = [{"role": m.role, "content": m.content} for m in messages]
        text = engine.tok.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        return engine.tok(text, add_special_tokens=False).input_ids

    def _payload(text, n_in, n_out, model, stopped):
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex[:12],
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop" if stopped else "length",
            }],
            "usage": {
                "prompt_tokens": n_in,
                "completion_tokens": n_out,
                "total_tokens": n_in + n_out,
            },
        }

    @app.get("/v1/models")
    def list_models():
        return {"object": "list", "data": [{"id": default_model, "object": "model", "owned_by": "juniper"}]}

    @app.post("/v1/chat/completions")
    def chat(req: ChatRequest):
        if req.temperature not in (0, 0.0):
            raise HTTPException(400, "this teaching server is greedy only")
        ids = _messages_to_ids(req.messages)
        if req.stream:
            def gen():
                from .engine import generate_kv_stream
                cid = "chatcmpl-" + uuid.uuid4().hex[:12]
                i = 0
                stopped = False
                for tid, info in generate_kv_stream(engine, ids, max_new=req.max_tokens):
                    if info.get("event") == "done":
                        stopped = info["stopped"]
                        break
                    piece = engine.tok.decode([tid], skip_special_tokens=True)
                    delta = {"role": "assistant", "content": piece} if i == 0 else {"content": piece}
                    chunk = {
                        "id": cid, "object": "chat.completion.chunk",
                        "created": int(time.time()), "model": req.model or default_model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    yield "data: " + json.dumps(chunk) + "\n\n"
                    i += 1
                end = {
                    "id": cid, "object": "chat.completion.chunk",
                    "created": int(time.time()), "model": req.model or default_model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop" if stopped else "length"}],
                }
                yield "data: " + json.dumps(end) + "\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(gen(), media_type="text/event-stream")
        text, new_ids, stopped, stats = _generate_from_ids(ids, req.max_tokens)
        body = _payload(text, len(ids), len(new_ids), req.model or default_model, stopped)
        body["stats"] = stats
        return body

    @app.post("/v1/completions")
    def complete(req: CompletionRequest):
        ids = engine.tok(req.prompt, add_special_tokens=False).input_ids
        text, new_ids, stopped, stats = _generate_from_ids(ids, req.max_tokens)
        return {
            "id": "cmpl-" + uuid.uuid4().hex[:12],
            "object": "text_completion",
            "created": int(time.time()),
            "model": req.model or default_model,
            "choices": [{"index": 0, "text": text, "finish_reason": "stop" if stopped else "length"}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(new_ids), "total_tokens": len(ids) + len(new_ids)},
            "stats": stats,
        }

    return app
