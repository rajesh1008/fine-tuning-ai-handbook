"""KV-cache memory envelopes for Scribe, including GQA, width and prefix sharing."""
from ch58.common import N_LAYERS, N_HEADS, HEAD_DIM, PARAMS


# [listing: kv-bytes]
def kv_bytes(seq, layers=N_LAYERS, kv_heads=N_HEADS, dim=HEAD_DIM,
             width=4, n_req=1, prefix=0):
    """Bytes of K and V. Shared prefix is stored once; the rest is per request."""
    per = 2 * layers * kv_heads * dim * width
    unique = n_req * max(seq - prefix, 0) + prefix
    return unique * per
# [/listing]


def weight_bytes(params=PARAMS, width=4):
    return params * width


def table(seq=128, n_req=16, prefix=46):
    rows = []
    for name, heads, width in (
        ("mha_fp32", 4, 4),
        ("gqa2_fp32", 2, 4),
        ("mqa_fp32", 1, 4),
        ("mha_fp16", 4, 2),
        ("mha_int8", 4, 1),
        ("gqa2_int8", 2, 1),
    ):
        rows.append({
            "name": name,
            "kv_heads": heads,
            "width": width,
            "bytes_one": kv_bytes(seq, kv_heads=heads, width=width, n_req=1, prefix=0),
            "bytes_n": kv_bytes(seq, kv_heads=heads, width=width, n_req=n_req, prefix=0),
            "bytes_prefix": kv_bytes(seq, kv_heads=heads, width=width, n_req=n_req, prefix=prefix),
        })
    return rows


if __name__ == "__main__":
    from ch58.common import cached
    def run(log):
        rows = table()
        for r in rows:
            log(f"{r['name']} one={r['bytes_one']} n16={r['bytes_n']} "
                f"n16_prefix46={r['bytes_prefix']}")
        w = weight_bytes()
        log(f"weight_fp32 {w}")
        return {"rows": rows, "weight_fp32": w, "seq": 128, "n_req": 16, "prefix": 46}
    cached("kv-sim", run)
