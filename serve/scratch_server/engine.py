"""A CPU teaching engine: greedy prefill/decode with a paged KV cache."""
from __future__ import annotations
import time
import torch
from transformers import DynamicCache
from .paging import BlockPool

def _shapes(model):
    c = model.config
    layers = c.num_hidden_layers
    heads = c.num_attention_heads
    dim = c.hidden_size // heads
    return layers, heads, dim


def _kv(past, layer):
    """Return (key, value) as (heads, seq, dim) from a cache or legacy tuple."""
    if hasattr(past, "layers"):
        k, v = past.layers[layer].keys, past.layers[layer].values
    else:
        k, v = past[layer][0], past[layer][1]
    if k.dim() == 4:  # (batch, heads, seq, dim) or (batch, seq, heads, dim)
        if k.shape[1] == k.shape[2]:
            # ambiguous; prefer heads-second if it matches n_heads later
            k, v = k[0], v[0]
        else:
            k, v = k[0], v[0]
    return k, v


# [listing: prefill-decode]
@torch.no_grad()
def prefill(model, input_ids):
    ids = torch.tensor([input_ids], dtype=torch.long)
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True)
    return int(out.logits[0, -1].argmax()), out.past_key_values

@torch.no_grad()
def decode_one(model, token, past, position):
    ids = torch.tensor([[token]], dtype=torch.long)
    pos = torch.tensor([[position]], dtype=torch.long)
    out = model(input_ids=ids, past_key_values=past, position_ids=pos, use_cache=True)
    return int(out.logits[0, -1].argmax()), out.past_key_values
# [/listing]


class ScratchEngine:
    def __init__(self, model, tok, block_size=16, n_blocks=512, inject="none"):
        self.model, self.tok = model, tok
        self.inject = inject
        layers, heads, dim = _shapes(model)
        self.layers, self.heads, self.dim = layers, heads, dim
        self.pool = BlockPool(layers, heads, dim, block_size=block_size, n_blocks=n_blocks)
        self.eos = tok.eos_token_id
        self._layout = None  # "bhtd" or "bthd", set on first prefill

    def _layout_of(self, past):
        if self._layout:
            return self._layout
        if hasattr(past, "layers"):
            k = past.layers[0].keys
        else:
            k = past[0][0]
        # (1, heads, seq, dim) vs (1, seq, heads, dim)
        if k.shape[-1] == self.dim and k.shape[1] == self.heads:
            self._layout = "bhtd"
        elif k.shape[-1] == self.dim and k.shape[2] == self.heads:
            self._layout = "bthd"
        else:
            self._layout = "bhtd"
        return self._layout

    def _as_htd(self, k):
        """(1, ?, ?, dim) -> (heads, seq, dim)."""
        k = k[0]
        if k.shape[0] == self.heads:
            return k
        return k.transpose(0, 1)

    def _write_past(self, block_ids, past, n_tokens):
        layout = self._layout_of(past)
        for layer in range(self.layers):
            if hasattr(past, "layers"):
                k, v = past.layers[layer].keys, past.layers[layer].values
            else:
                k, v = past[layer]
            k, v = self._as_htd(k), self._as_htd(v)
            self.pool.write_seq(block_ids, layer, k[:, :n_tokens], v[:, :n_tokens], n_tokens)

    def _write_last(self, block_ids, past, pos):
        for layer in range(self.layers):
            if hasattr(past, "layers"):
                k, v = past.layers[layer].keys, past.layers[layer].values
            else:
                k, v = past[layer]
            k, v = self._as_htd(k), self._as_htd(v)
            self.pool.write_token(block_ids, layer, pos, k[:, -1], v[:, -1])

    def start(self, input_ids):
        """Prefill a prompt, allocate pages, return (first_token, block_ids, n_cached, ms)."""
        n = len(input_ids)
        ids = self.pool.alloc(n + 8)  # a little headroom for decode; caller may realloc
        if ids is None:
            return None
        t0 = time.perf_counter()
        tok, past = prefill(self.model, input_ids)
        ms = (time.perf_counter() - t0) * 1e3
        self._write_past(ids, past, n)
        return tok, ids, n, ms, past

    def grow(self, block_ids, n_cached, need):
        have = len(block_ids) * self.pool.block_size
        if need <= have:
            return block_ids
        extra = self.pool.alloc(need - have)
        if extra is None:
            return None
        return block_ids + extra

    @torch.no_grad()
    def decode_batch(self, states):
        """One greedy decode step for a list of running states (each has block_ids, n_cached, last_tok)."""
        if self.inject == "swap_pages" and len(states) >= 2:
            states[0].block_ids, states[1].block_ids = states[1].block_ids, states[0].block_ids
            self.inject = "swap_pages_done"  # once
        B = len(states)
        max_len = max(s.n_cached for s in states)
        last = torch.tensor([[s.last_tok] for s in states], dtype=torch.long)
        pos = torch.tensor([[s.n_cached] for s in states], dtype=torch.long)
        mask = torch.zeros(B, max_len + 1, dtype=torch.long)
        ks, vs = [], []
        for layer in range(self.layers):
            k = torch.zeros(B, self.heads, max_len, self.dim)
            v = torch.zeros_like(k)
            for b, s in enumerate(states):
                pad = max_len - s.n_cached
                self.pool.gather(s.block_ids, s.n_cached, max_len, k[b], v[b], layer, pad)
                mask[b, pad:] = 1
            ks.append(k)
            vs.append(v)
        past = DynamicCache(ddp_cache_data=[(k, v) for k, v in zip(ks, vs)],
                            config=self.model.config)
        t0 = time.perf_counter()
        out = self.model(input_ids=last, attention_mask=mask, position_ids=pos,
                         past_key_values=past, use_cache=True)
        ms = (time.perf_counter() - t0) * 1e3
        nxt = out.logits[:, -1].argmax(-1).tolist()
        past = out.past_key_values
        for b, s in enumerate(states):
            for layer in range(self.layers):
                if hasattr(past, "layers"):
                    k, v = past.layers[layer].keys, past.layers[layer].values
                else:
                    k, v = past[layer]
                # k: (B, heads, seq, dim) or (B, seq, heads, dim)
                if k.shape[1] == self.heads:
                    kt, vt = k[b, :, -1], v[b, :, -1]
                else:
                    kt, vt = k[b, -1], v[b, -1]
                    if kt.dim() == 2:  # (heads, dim) after [b, -1] on (B, seq, heads, dim)
                        pass
                    else:
                        kt, vt = k[b, :, -1], v[b, :, -1]
                self.pool.write_token(s.block_ids, layer, s.n_cached, kt, vt)
        return nxt, ms, past

    def release(self, block_ids):
        if block_ids:
            self.pool.release(block_ids)


class ReqState:
    __slots__ = ("rid", "input_ids", "block_ids", "n_cached", "last_tok",
                 "output_ids", "t_arrive", "t_first", "t_done", "max_new",
                 "prefill_ms", "oom")

    def __init__(self, rid, input_ids, max_new, t_arrive):
        self.rid, self.input_ids, self.max_new = rid, input_ids, max_new
        self.block_ids, self.n_cached, self.last_tok = [], 0, None
        self.output_ids = []
        self.t_arrive, self.t_first, self.t_done = t_arrive, None, None
        self.prefill_ms, self.oom = None, False


    def stopped(self, eos):
        return (self.last_tok == eos) or (len(self.output_ids) >= self.max_new)


@torch.no_grad()
def generate_kv(engine, input_ids, max_new=72):
    """Greedy generate with the paged cache. Returns (new_ids, stopped, stats)."""
    t0 = time.perf_counter()
    started = engine.start(input_ids)
    if started is None:
        raise RuntimeError("out of KV blocks")
    tok, blocks, n, prefill_ms, _ = started
    st = ReqState("g", input_ids, max_new, t0)
    st.block_ids, st.n_cached, st.last_tok = blocks, n, tok
    st.output_ids = [tok]
    st.t_first = time.perf_counter()
    decode_ms = []
    while not st.stopped(engine.eos):
        grown = engine.grow(st.block_ids, st.n_cached + 1, st.n_cached + 1)
        if grown is None:
            break
        st.block_ids = grown
        nxt, ms, past = engine.decode_batch([st])
        # write_last may have used batched tensors; fall back to per-request write
        decode_ms.append(ms)
        st.n_cached += 1
        st.last_tok = int(nxt[0])
        st.output_ids.append(st.last_tok)
    st.t_done = time.perf_counter()
    stopped = st.last_tok == engine.eos
    if stopped and st.output_ids and st.output_ids[-1] == engine.eos:
        # keep eos in the id list so the stop flag matches sft.generate, but decode text will skip it
        pass
    engine.release(st.block_ids)
    stats = {
        "prefill_ms": prefill_ms,
        "decode_ms_mean": sum(decode_ms) / max(len(decode_ms), 1),
        "decode_steps": len(decode_ms),
        "ttft_s": st.t_first - t0,
        "total_s": st.t_done - t0,
        "n_new": len(st.output_ids),
    }
    return st.output_ids, stopped, stats



def generate_kv_stream(engine, input_ids, max_new=72):
    """Yield (token_id, info) as tokens are produced. info is 'first' or 'tok', then a final dict."""
    t0 = time.perf_counter()
    started = engine.start(input_ids)
    if started is None:
        raise RuntimeError("out of KV blocks")
    tok, blocks, n, prefill_ms, _ = started
    st = ReqState("g", input_ids, max_new, t0)
    st.block_ids, st.n_cached, st.last_tok = blocks, n, tok
    st.output_ids = [tok]
    st.t_first = time.perf_counter()
    yield tok, {"event": "first", "ttft_s": st.t_first - t0, "prefill_ms": prefill_ms}
    decode_ms = []
    while not st.stopped(engine.eos):
        grown = engine.grow(st.block_ids, st.n_cached + 1, st.n_cached + 1)
        if grown is None:
            break
        st.block_ids = grown
        nxt, ms, _past = engine.decode_batch([st])
        decode_ms.append(ms)
        st.n_cached += 1
        st.last_tok = int(nxt[0])
        st.output_ids.append(st.last_tok)
        yield st.last_tok, {"event": "tok"}
    st.t_done = time.perf_counter()
    engine.release(st.block_ids)
    yield None, {
        "event": "done",
        "stopped": st.last_tok == engine.eos,
        "prefill_ms": prefill_ms,
        "decode_ms_mean": sum(decode_ms) / max(len(decode_ms), 1),
        "decode_steps": len(decode_ms),
        "ttft_s": st.t_first - t0,
        "total_s": st.t_done - t0,
        "n_new": len(st.output_ids),
        "output_ids": st.output_ids,
    }


@torch.no_grad()
def generate_no_kv(model, tok, input_ids, max_new=72):
    """Re-prefill the growing context at every step. Returns (new_ids, stopped, stats)."""
    eos = tok.eos_token_id
    ids = list(input_ids)
    new, t0 = [], time.perf_counter()
    prefill_ms = None
    step_ms = []
    stopped = False
    for i in range(max_new):
        t1 = time.perf_counter()
        x = torch.tensor([ids], dtype=torch.long)
        logits = model(input_ids=x).logits[0, -1]
        tok_id = int(logits.argmax())
        dt = (time.perf_counter() - t1) * 1e3
        if i == 0:
            prefill_ms = dt
            ttft = time.perf_counter() - t0
        else:
            step_ms.append(dt)
        ids.append(tok_id)
        new.append(tok_id)
        if tok_id == eos:
            stopped = True
            break
    return new, stopped, {
        "prefill_ms": prefill_ms,
        "decode_ms_mean": sum(step_ms) / max(len(step_ms), 1),
        "decode_steps": len(step_ms),
        "ttft_s": ttft,
        "total_s": time.perf_counter() - t0,
        "n_new": len(new),
    }
