"""KV export cost (PD teaching stand-in), CPU offload copy, and fp32 block bytes."""
import io
import time
import torch
from ch58.common import *
from serve.scratch_server.engine import ScratchEngine, prefill
from serve.scratch_server.spec import snapshot_pages
from serve.scratch_server.prefix import common_prefix_len


def main():
    model, tok = load_merged_scribe()
    rows = notes()
    pids = prompts_for(tok, rows)
    eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=N_BLOCKS)

    def kv_export(log):
        ids = pids[0]
        started = eng.start(ids)
        tok0, blocks, n, prefill_ms, _ = started
        ks, vs = snapshot_pages(eng, blocks, n)
        payload = {"k": ks, "v": vs, "n": n}
        buf = io.BytesIO()
        t0 = time.perf_counter()
        torch.save(payload, buf)
        save_s = time.perf_counter() - t0
        nbytes = buf.tell()
        buf.seek(0)
        t0 = time.perf_counter()
        _ = torch.load(buf, map_location="cpu", weights_only=False)
        load_s = time.perf_counter() - t0
        # memcpy of the raw tensors
        t0 = time.perf_counter()
        copies = [([k.clone() for k in ks], [v.clone() for v in vs])]
        copy_s = time.perf_counter() - t0
        raw = sum(t.numel() * t.element_size() for t in ks + vs)
        # labelled envelope, not a NIC measurement: 10 Gbps = 1.25e9 bytes/s
        link_Bps = 10e9 / 8
        envelope_s = raw / link_Bps
        eng.release(blocks)
        out = {
            "prompt_tokens": n,
            "prefill_ms": round(prefill_ms, 4),
            "raw_kv_bytes": raw,
            "serialized_bytes": nbytes,
            "save_s": round(save_s, 6),
            "load_s": round(load_s, 6),
            "memcpy_s": round(copy_s, 6),
            "memcpy_MBps": round((raw / copy_s) / 1e6, 2) if copy_s else None,
            "link_gbps_assumed": 10,
            "envelope_transfer_s": round(envelope_s, 6),
        }
        log(" ".join(f"{k} {v}" for k, v in out.items()))
        return out

    cached("try-kv-export", kv_export)

    def offload(log):
        """Copy every reserved page to a second CPU buffer and back. Teaching offload."""
        pool = eng.pool
        dest_k = torch.empty_like(pool.k)
        dest_v = torch.empty_like(pool.v)
        t0 = time.perf_counter()
        dest_k.copy_(pool.k)
        dest_v.copy_(pool.v)
        to_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pool.k.copy_(dest_k)
        pool.v.copy_(dest_v)
        fro_s = time.perf_counter() - t0
        nbytes = pool.k.numel() * pool.k.element_size() * 2
        out = {
            "reserved_bytes": nbytes,
            "copy_to_s": round(to_s, 6),
            "copy_from_s": round(fro_s, 6),
            "copy_to_MBps": round((nbytes / to_s) / 1e6, 2) if to_s else None,
        }
        log(" ".join(f"{k} {v}" for k, v in out.items()))
        return out

    cached("try-offload", offload)

    def prefix_share(log):
        plen = common_prefix_len(pids)
        mean_len = sum(len(p) for p in pids) / len(pids)
        # after decode, seq ~= prompt + mean_new from fp32 grade if present
        mean_new = results().get("grade-fp32-16", {}).get("value", {}).get("mean_new", 41.2)
        seq = mean_len + mean_new
        per = kv_bytes_per_token()
        no_share = per * seq * len(pids)
        share = per * (plen + (seq - plen) * len(pids))
        out = {
            "n": len(pids),
            "common_prefix": plen,
            "mean_prompt": round(mean_len, 2),
            "mean_seq": round(seq, 2),
            "bytes_no_share": int(no_share),
            "bytes_share": int(share),
            "saved_bytes": int(no_share - share),
            "saved_frac": round(1 - share / no_share, 4),
        }
        log(" ".join(f"{k} {v}" for k, v in out.items()))
        return out

    cached("try-prefix-share-bytes", prefix_share)
    drop(eng, model)


if __name__ == "__main__":
    main()
