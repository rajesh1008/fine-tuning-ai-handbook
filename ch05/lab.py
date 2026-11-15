"""Chapter 5 lab: count where Wren's parameters live and what the KV cache costs."""
from kiln.wren import Wren, WrenConfig
from collections import Counter
# [listing: params]
m = Wren(WrenConfig())
groups = Counter()
for n, p in m.named_parameters():
    key = "embedding (tied)" if n.startswith("emb") else "attention" if ".att." in n else \
          "feed-forward" if any(k in n for k in (".up", ".gate", ".down")) else "norms"
    groups[key] += p.numel()
print("== params ==")
for k, v in groups.most_common(): print(f"{k:16s} {v:8,d}  {v / m.n_params():.1%}")
# [/listing]
# [listing: kv]
print("== kv-size ==")
for kvh in (4, 2, 1):
    c = WrenConfig(n_kv_head=kvh)
    per_tok = 2 * c.n_layer * kvh * (c.d // c.n_head) * 4      # K and V, fp32 bytes
    print(f"KV heads {kvh}: {per_tok:5d} bytes/token  params {Wren(c).n_params():,}")
# [/listing]
