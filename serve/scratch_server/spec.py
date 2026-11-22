"""Speculative decoding on the teaching server (greedy, CPU)."""
from __future__ import annotations
import copy
import time
import torch
from transformers import DynamicCache
from .engine import ScratchEngine, ReqState, prefill, decode_one
from .prefix import PrefixCache


def make_layer_draft(model, n_layers=2):
    """A 2-layer weight copy of a GPT-NeoX, same tokenizer, fewer blocks."""
    draft = copy.deepcopy(model)
    draft.gpt_neox.layers = torch.nn.ModuleList(list(draft.gpt_neox.layers)[:n_layers])
    draft.config.num_hidden_layers = n_layers
    draft.eval()
    for p in draft.parameters():
        p.requires_grad_(False)
    return draft


def ngram_propose(context, gamma, n=3):
    """Prompt-lookup draft: copy the tokens that followed the last n-gram in context."""
    if len(context) < n:
        return []
    key = tuple(context[-n:])
    hay = context[:-1]
    found = None
    for i in range(len(hay) - n, -1, -1):
        if tuple(hay[i:i + n]) == key:
            found = i + n
            break
    if found is None:
        return []
    return list(context[found:found + gamma])


def _gather_past(engine, block_ids, n_cached):
    ks, vs = [], []
    for layer in range(engine.layers):
        k = torch.zeros(1, engine.heads, n_cached, engine.dim)
        v = torch.zeros_like(k)
        engine.pool.gather(block_ids, n_cached, n_cached, k[0], v[0], layer, 0)
        ks.append(k)
        vs.append(v)
    return DynamicCache(ddp_cache_data=list(zip(ks, vs)), config=engine.model.config)


def _as_htd(engine, k):
    k = k[0] if k.dim() == 4 else k
    if k.shape[0] == engine.heads:
        return k
    return k.transpose(0, 1)


def truncate_cache(past, length, model):
    """Keep the first `length` positions of a DynamicCache or tuple past."""
    pairs = []
    n_layers = model.config.num_hidden_layers
    for layer in range(n_layers):
        if hasattr(past, "layers"):
            k, v = past.layers[layer].keys, past.layers[layer].values
        else:
            k, v = past[layer]
        pairs.append((k[:, :, :length] if k.shape[1] != k.shape[2] or k.shape[-1] != length else k[:, :, :length],
                      v[:, :, :length] if v.dim() == 4 else v[:length]))
        # Prefer (batch, heads, seq, dim) slice on dim 2
        if k.dim() == 4:
            # detect seq axis: it equals the current length (or longer)
            if k.shape[2] >= length and k.shape[1] == model.config.num_attention_heads:
                pairs[-1] = (k[:, :, :length].contiguous(), v[:, :, :length].contiguous())
            elif k.shape[1] >= length:
                pairs[-1] = (k[:, :length].contiguous(), v[:, :length].contiguous())
    return DynamicCache(ddp_cache_data=pairs, config=model.config)


def snapshot_pages(engine, block_ids, n_tokens):
    ks, vs = [], []
    for layer in range(engine.layers):
        k = torch.zeros(engine.heads, n_tokens, engine.dim)
        v = torch.zeros_like(k)
        engine.pool.gather(block_ids, n_tokens, n_tokens, k, v, layer, 0)
        ks.append(k.contiguous().clone())
        vs.append(v.contiguous().clone())
    return ks, vs


def write_snapshot(engine, block_ids, ks, vs, n_tokens):
    for layer in range(engine.layers):
        engine.pool.write_seq(block_ids, layer, ks[layer], vs[layer], n_tokens)


@torch.no_grad()
def warm_prefix(engine, prefix_ids, cache: PrefixCache):
    """Prefill only the shared prefix and store a frozen snapshot."""
    tok, past = prefill(engine.model, prefix_ids)
    n = len(prefix_ids)
    # write into temporary pages, snapshot, release
    ids = engine.pool.alloc(n)
    if ids is None:
        raise RuntimeError("out of KV blocks while warming the prefix")
    engine._write_past(ids, past, n)
    ks, vs = snapshot_pages(engine, ids, n)
    cache.put(prefix_ids, ks, vs)
    engine.pool.release(ids)
    return n, tok


@torch.no_grad()
def start_with_prefix(engine, input_ids, cache: PrefixCache):
    """Prefill, reusing a frozen prefix snapshot when one hits."""
    n_hit, rec = cache.lookup(input_ids)
    n = len(input_ids)
    ids = engine.pool.alloc(n + 8)
    if ids is None:
        return None
    t0 = time.perf_counter()
    if n_hit <= 0:
        tok, past = prefill(engine.model, input_ids)
        engine._write_past(ids, past, n)
        ms = (time.perf_counter() - t0) * 1e3
        return tok, ids, n, ms, past, 0, n
    if n_hit == n:
        # prompt is exactly the cached prefix; still need a first generated token
        write_snapshot(engine, ids, rec["k"], rec["v"], n_hit)
        past = _gather_past(engine, ids, n_hit)
        # decode a dummy? we don't have the next token. Run a 0-length... use last prefix token through decode.
        # Cheaper: one-token decode is wrong. Recompute last position via a 1-token suffix if possible.
        # If the whole prompt is cached, take the last token of the prompt as... no, we need logits at the last prefix position.
        # Snapshot did not store logits. Re-run the last token with past of n-1.
        if n_hit == 1:
            tok, past = prefill(engine.model, input_ids)
            engine._write_past(ids, past, n)
            ms = (time.perf_counter() - t0) * 1e3
            return tok, ids, n, ms, past, 0, n
        write_snapshot(engine, ids, [t[:, :-1] for t in rec["k"]], [t[:, :-1] for t in rec["v"]], n_hit - 1)
        preds, past, _ = verify_forward(engine, ids, n_hit - 1, [input_ids[-1]])
        write_new_kv(engine, ids, past, n_hit - 1, 1)
        tok = int(preds[0])
        ms = (time.perf_counter() - t0) * 1e3
        return tok, ids, n, ms, past, n_hit, 1
    write_snapshot(engine, ids, rec["k"], rec["v"], n_hit)
    suffix = input_ids[n_hit:]
    past = _gather_past(engine, ids, n_hit)
    x = torch.tensor([suffix], dtype=torch.long)
    pos = torch.arange(n_hit, n)[None]
    mask = torch.ones(1, n, dtype=torch.long)
    out = engine.model(input_ids=x, attention_mask=mask, position_ids=pos,
                       past_key_values=past, use_cache=True)
    tok = int(out.logits[0, -1].argmax())
    engine._write_past(ids, out.past_key_values, n)
    ms = (time.perf_counter() - t0) * 1e3
    return tok, ids, n, ms, out.past_key_values, n_hit, n - n_hit


@torch.no_grad()
def verify_forward(engine, block_ids, n_cached, tokens):
    """One target forward over `tokens` (not yet in the pages). Returns argmax list of len(tokens)."""
    past = _gather_past(engine, block_ids, n_cached)
    x = torch.tensor([tokens], dtype=torch.long)
    t = len(tokens)
    pos = torch.arange(n_cached, n_cached + t)[None]
    mask = torch.ones(1, n_cached + t, dtype=torch.long)
    t0 = time.perf_counter()
    out = engine.model(input_ids=x, attention_mask=mask, position_ids=pos,
                       past_key_values=past, use_cache=True)
    ms = (time.perf_counter() - t0) * 1e3
    preds = out.logits[0].argmax(-1).tolist()
    return preds, out.past_key_values, ms


def write_new_kv(engine, block_ids, past, n_cached, n_new):
    """Write the last n_new positions of `past` into pages starting at n_cached."""
    grown = engine.grow(block_ids, n_cached, n_cached + n_new)
    if grown is None:
        return None
    for layer in range(engine.layers):
        if hasattr(past, "layers"):
            k, v = past.layers[layer].keys, past.layers[layer].values
        else:
            k, v = past[layer]
        k, v = _as_htd(engine, k), _as_htd(engine, v)
        for i in range(n_new):
            engine.pool.write_token(grown, layer, n_cached + i, k[:, n_cached + i], v[:, n_cached + i])
    return grown


def accept_draft(draft_ids, target_preds):
    """Greedy accept. target_preds[i] predicts the token after tokens[i]."""
    accepted = []
    for i, d in enumerate(draft_ids):
        if d != target_preds[i]:
            return accepted, target_preds[i]
        accepted.append(d)
    bonus = target_preds[len(draft_ids)]
    return accepted, bonus


def _sync_draft_past(draft_model, draft_past, n_cached, last_tok, acc, q, bonus):
    """Return draft past of length n_cached + 1 + len(acc), not including bonus.

    On entry, draft_past was built by proposing from a cache of length n_cached
    (prompt/accepted prefix, last_tok not yet written). After gamma decodes it has
    length n_cached + gamma and holds last_tok + q[0:-1].
    """
    k_acc = len(acc)
    gamma = len(q)
    want = n_cached + 1 + k_acc  # includes old last_tok and acc, not bonus
    if k_acc == gamma:
        # need to append the last draft token q[-1]
        _, draft_past = decode_one(draft_model, q[-1], draft_past, n_cached + gamma)
        # now length n_cached + 1 + gamma, good
        return draft_past
    return truncate_cache(draft_past, want, draft_model)


@torch.no_grad()
def generate_kv_prefix(engine, input_ids, cache, max_new=72):
    """Greedy generate using a prefix cache for the prefill."""
    t0 = time.perf_counter()
    started = start_with_prefix(engine, input_ids, cache)
    if started is None:
        raise RuntimeError("out of KV blocks")
    tok, blocks, n, prefill_ms, _past, n_hit, n_compute = started
    st = ReqState("p", input_ids, max_new, t0)
    st.block_ids, st.n_cached, st.last_tok = blocks, n, tok
    st.output_ids = [tok]
    st.t_first = time.perf_counter()
    decode_ms = []
    while not (st.last_tok == engine.eos or len(st.output_ids) >= max_new):
        grown = engine.grow(st.block_ids, st.n_cached + 1, st.n_cached + 1)
        if grown is None:
            break
        st.block_ids = grown
        nxt, ms, _ = engine.decode_batch([st])
        decode_ms.append(ms)
        st.n_cached += 1
        st.last_tok = int(nxt[0])
        st.output_ids.append(st.last_tok)
    st.t_done = time.perf_counter()
    engine.release(st.block_ids)
    return st.output_ids, st.last_tok == engine.eos, {
        "prefill_ms": prefill_ms,
        "decode_ms_mean": sum(decode_ms) / max(len(decode_ms), 1),
        "decode_steps": len(decode_ms),
        "ttft_s": st.t_first - t0,
        "total_s": st.t_done - t0,
        "n_new": len(st.output_ids),
        "prefix_hit": n_hit,
        "suffix_prefill_tokens": n_compute,
    }


@torch.no_grad()
def generate_spec(engine, input_ids, draft_model=None, gamma=4, max_new=72,
                  inject="none", ngram_n=0):
    """Greedy speculative generate. Returns (new_ids, stopped, stats).

    inject='accept_all' skips the target check and keeps every draft token.
    """
    t0 = time.perf_counter()
    raw = engine.start(input_ids)
    if raw is None:
        raise RuntimeError("out of KV blocks")
    tok, blocks, n, prefill_ms, _past = raw
    st = ReqState("s", input_ids, max_new, t0)
    st.block_ids, st.n_cached, st.last_tok = blocks, n, tok
    st.output_ids = [tok]
    st.t_first = time.perf_counter()

    draft_past = None
    draft_pref_ms = 0.0
    if draft_model is not None:
        t_d = time.perf_counter()
        _, draft_past = prefill(draft_model, input_ids)
        draft_pref_ms = (time.perf_counter() - t_d) * 1e3

    proposed = accepted_total = verify_calls = 0
    draft_ms, verify_ms = [], []
    ngram_hits = 0
    context = list(input_ids) + [tok]

    def _stopped():
        return st.last_tok == engine.eos or len(st.output_ids) >= max_new

    while not _stopped():
        room = max_new - len(st.output_ids)
        if room <= 0:
            break
        this_gamma = 0 if room == 1 else min(gamma, room - 1)
        t_d = time.perf_counter()
        q = []
        if this_gamma and ngram_n:
            q = ngram_propose(context, this_gamma, n=ngram_n)
            if q:
                ngram_hits += 1
        elif this_gamma and draft_model is not None:
            d_past = draft_past
            d_tok = st.last_tok
            d_pos = st.n_cached
            for _ in range(this_gamma):
                d_tok, d_past = decode_one(draft_model, d_tok, d_past, d_pos)
                q.append(int(d_tok))
                d_pos += 1
                if d_tok == engine.eos:
                    break
            draft_past = d_past
        draft_ms.append((time.perf_counter() - t_d) * 1e3)

        if not q:
            grown = engine.grow(st.block_ids, st.n_cached + 1, st.n_cached + 1)
            if grown is None:
                break
            st.block_ids = grown
            nxt, ms, _ = engine.decode_batch([st])
            verify_ms.append(ms)
            verify_calls += 1
            st.n_cached += 1
            st.last_tok = int(nxt[0])
            st.output_ids.append(st.last_tok)
            context.append(st.last_tok)
            continue

        proposed += len(q)
        tokens = [st.last_tok] + list(q)
        preds, past, vms = verify_forward(engine, st.block_ids, st.n_cached, tokens)
        verify_ms.append(vms)
        verify_calls += 1
        if inject == "accept_all":
            acc = list(q)
            bonus = preds[len(q)] if len(preds) > len(q) else preds[-1]
        else:
            acc, bonus = accept_draft(q, preds)
        # An accepted eos is a stop. Do not append a bonus token after it.
        if engine.eos in acc:
            acc = acc[:acc.index(engine.eos) + 1]
            add = list(acc)
            bonus = engine.eos
        else:
            add = list(acc) + [int(bonus)]
        accepted_total += len(acc)
        n_write = 1 + len(acc)
        grown = write_new_kv(engine, st.block_ids, past, st.n_cached, n_write)
        if grown is None:
            break
        if draft_model is not None and inject != "accept_all":
            draft_past = _sync_draft_past(draft_model, draft_past, st.n_cached, st.last_tok, acc, q, bonus)
        st.block_ids = grown
        st.n_cached += n_write
        st.output_ids.extend(add)
        context.extend(add)
        st.last_tok = int(add[-1])

    st.t_done = time.perf_counter()
    stopped = st.last_tok == engine.eos
    engine.release(st.block_ids)
    stats = {
        "prefill_ms": prefill_ms,
        "draft_prefill_ms": draft_pref_ms,
        "ttft_s": st.t_first - t0,
        "total_s": st.t_done - t0,
        "n_new": len(st.output_ids),
        "proposed": proposed,
        "accepted": accepted_total,
        "accept_rate": (accepted_total / proposed) if proposed else 0.0,
        "verify_calls": verify_calls,
        "mean_draft_ms": sum(draft_ms) / max(len(draft_ms), 1),
        "mean_verify_ms": sum(verify_ms) / max(len(verify_ms), 1),
        "ngram_hits": ngram_hits,
        "gamma": gamma,
        "inject": inject,
    }
    return st.output_ids, stopped, stats
