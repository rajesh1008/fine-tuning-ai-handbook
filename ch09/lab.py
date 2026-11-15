"""Chapter 9 lab: raw practice export -> cleaned, de-duplicated, redacted, decontaminated, versioned dataset."""
import csv, json, collections
from kiln import DATA, plots
from kiln.data.rawgen import write_export
from kiln.data.clean import normalise, content_filter
from kiln.data.dedup_minhash import near_dup_clusters, exact_clusters
from kiln.data.pii_redact import Redactor, score
from kiln.data.profile import profile, ngram_index, contaminated, contaminated_ids
from kiln.data.package import group_split, write_dataset
from kiln.juniper import load
from kiln.scoreboard import Scoreboard
write_export(); raw = DATA / "raw"
truth = json.loads((raw / "pms_truth.json").read_text()); clients = json.loads((raw / "pms_clients.json").read_text())
# [listing: load]
rows = list(csv.DictReader(open(raw / "pms_export.csv", encoding="utf-8")))
print("== stage-raw ==")
print(f"raw rows {len(rows)}   columns {list(rows[0])}")
# [/listing]
# [listing: clean]
fixed = sum(r["note"] != normalise(r["note"]) for r in rows)
for r in rows: r["note"] = normalise(r["note"])
reasons = collections.Counter(content_filter(r["note"]) for r in rows)
rows = [r for r in rows if content_filter(r["note"]) is None]
print("== stage-clean ==")
print(f"normalised {fixed} notes; dropped {dict((k, v) for k, v in reasons.items() if k)}; kept {len(rows)}")
# [/listing]
texts = {r["visit_id"]: r["note"] for r in rows}
# [listing: dedup]
ex = exact_clusters(texts)
nd, n_cand = near_dup_clusters(texts, threshold=0.7)
print("== stage-dedup ==")
print(f"exact-duplicate clusters remove {len(texts) - len(set(ex.values()))} rows")
print(f"MinHash LSH: {n_cand} candidate pairs, removes {len(texts) - len(set(nd.values()))} rows")
# [/listing]
def pr(pred):
    """Pair-level precision and recall against the planted duplicate groups."""
    g = lambda v: truth["dup_group"].get(v, v)
    ids = list(texts); same_t = collections.defaultdict(list); same_p = collections.defaultdict(list)
    for v in ids: same_t[g(v)].append(v); same_p[pred[v]].append(v)
    pairs = lambda d: {(a, b) for c in d.values() for i, a in enumerate(c) for b in c[i + 1:]}
    t, p = {tuple(sorted(x)) for x in pairs(same_t)}, {tuple(sorted(x)) for x in pairs(same_p)}
    return len(t & p) / max(1, len(p)), len(t & p) / max(1, len(t))
print("== dedup-score ==")
for name, pred in [("exact", ex), ("minhash", nd)]:
    p, r = pr(pred); print(f"{name:8s} pair precision {p:.3f}  pair recall {r:.3f}")
keep = {}
for r in sorted(rows, key=lambda r: r["visit_id"]): keep.setdefault(nd[r["visit_id"]], r)
rows = list(keep.values())
for r in rows: r["group"] = nd[r["visit_id"]]
# [listing: decontaminate]
evals = [n["text"] for n in load("test")]
leaked = set(truth["leaked"]) & {r["visit_id"] for r in rows}
IDX = ngram_index(evals, 8)
naive = {r["visit_id"] for r in rows if contaminated(r["note"], IDX)}
flag = contaminated_ids({r["visit_id"]: r["note"] for r in rows}, evals, n=13, min_frac=0.8)
print("== contamination ==")
for name, f in [("naive 8-gram, training side", naive), ("13-gram containment, eval side", flag)]:
    print(f"{name:32s} flagged {len(f):4d}  caught {len(f & leaked):3d} of {len(leaked)}  false alarms {len(f - leaked)}")
rows = [r for r in rows if r["visit_id"] not in flag]
# [/listing]
# [listing: redact]
red = Redactor(known_names=[c["name"] for c in clients] + ["Patel", "O'Brien", "Novak", "Hughes", "Kowalski", "Adeyemi", "Fraser", "Lindqvist"], strategy="pseudonym")
print("== pii ==")
for kind, (c, t) in score(red, rows, truth["pii"]).items(): print(f"{kind:9s} caught {c:4d} / {t:4d}  recall {c / t:.3f}")
for r in rows: r["note"], _ = red.redact(r["note"])
# [/listing]
print("== pii-example ==")
print(next(r["note"] for r in rows if "[PHONE_" in r["note"] and "[NAME_" in r["note"]))
print("== profile ==")
prof = profile(rows); print(json.dumps(prof))
# [listing: package]
splits = group_split(rows, key="group")
SYSTEM = "You are Juno-Triage. Classify the call as routine, urgent or emergency."
formats = {"encoder": lambda r: {"text": r["note"], "label": r["triage"]},
           "decoder": lambda r: {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["note"]},
                                              {"role": "assistant", "content": r["triage"]}]},
           "retrieval": lambda r: {"id": r["visit_id"], "text": r["note"], "meta": {"clinic": r["clinic"], "date": r["date"], "species": r["species"]}}}
man = write_dataset(DATA / "juniper_notes_v1", splits, {"minhash_threshold": 0.7, "ngram": 8, "pii": "hmac-pseudonym"}, formats)
print("== package ==")
for k, v in man["files"].items():
    if k.startswith("decoder"): print(f"{k:22s} {v['rows']:5d} rows  sha256 {v['sha256'][:12]}")
# [/listing]
sizes = collections.Counter(collections.Counter(nd.values()).values())
f, ax = plots.fig(6, 3.6)
ax.bar([str(k) for k in sorted(sizes)], [sizes[k] for k in sorted(sizes)], color=plots.PALETTE[0])
ax.set_yscale("log"); ax.set_xlabel("cluster size (notes that are near-copies of each other)"); ax.set_ylabel("number of clusters (log)")
print("figure", plots.save(f, 9, "dup_clusters").name)
f, ax = plots.fig(6, 3.6)
for i, lab in enumerate(["routine", "urgent", "emergency"]):
    ax.hist([len(r["note"].split()) for r in rows if r["triage"] == lab], bins=30, histtype="step", lw=2, label=lab, color=plots.PALETTE[i], ls=["-", "--", ":"][i])
ax.set_xlabel("words per note"); ax.set_ylabel("notes"); ax.legend(frameon=False)
print("figure", plots.save(f, 9, "length_profile").name)
sb = Scoreboard(); sb.record(9, "juniper_notes_v1_rows", len(rows), "rows", "cleaned, deduplicated, redacted, decontaminated")
sb.record(9, "minhash_dup_pair_recall", round(pr(nd)[1], 3), "", "MinHash LSH 32x4, Jaccard >= 0.7, planted duplicates")
json.dump({"rows": len(rows), "flag": sorted(flag)}, open(DATA / "raw" / "ch09_state.json", "w"))
