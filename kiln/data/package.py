"""Write a versioned dataset: JSONL splits, a manifest with hashes, and a dataset card (Chapter 9)."""
import json, hashlib, random, datetime

# [listing: split]
def group_split(rows, key, frac=(0.8, 0.1, 0.1), seed=7):
    """Split by group (here, the patient's duplicate cluster) so near-copies never straddle splits."""
    groups = sorted({r[key] for r in rows}); random.Random(seed).shuffle(groups)
    a, b = int(frac[0] * len(groups)), int((frac[0] + frac[1]) * len(groups))
    which = {g: "train" if i < a else "dev" if i < b else "test" for i, g in enumerate(groups)}
    out = {"train": [], "dev": [], "test": []}
    for r in rows: out[which[r[key]]].append(r)
    return out
# [/listing]

# [listing: manifest]
def write_dataset(d, splits, params, formats):
    d.mkdir(parents=True, exist_ok=True); files = {}
    for fmt, conv in formats.items():
        for name, rows in splits.items():
            p = d / f"{fmt}_{name}.jsonl"
            p.write_text("".join(json.dumps(conv(r), ensure_ascii=False) + "\n" for r in rows))
            files[p.name] = {"rows": len(rows), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    man = {"name": d.name, "created": str(datetime.date(2026, 11, 15)), "params": params, "files": files}
    (d / "manifest.json").write_text(json.dumps(man, indent=1)); return man
# [/listing]
