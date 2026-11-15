"""Write ch09/dataset_card.md from the manifest and profile, so the card can never drift from the data."""
import json
from kiln import DATA, ROOT
from kiln.data.profile import profile
d = DATA / "juniper_notes_v1"; man = json.loads((d / "manifest.json").read_text())
rows = [json.loads(l)["meta"] | {"note": json.loads(l)["text"]} for f in ("train", "dev", "test") for l in open(d / f"retrieval_{f}.jsonl")]
enc = [json.loads(l) for f in ("train", "dev", "test") for l in open(d / f"encoder_{f}.jsonl")]
for r, e in zip(rows, enc): r["triage"] = e["label"]
p = profile(rows)
# [listing: card]
card = f"""# Dataset card: {man['name']}
**Summary.** Juniper triage and consult notes, cleaned, de-duplicated, pseudonymised and decontaminated
against the Juniper test set. Synthetic: every record is invented for teaching.
**Intended use.** Fine-tuning and evaluating Juno-Triage. **Not for** clinical use or for training on doses.
**Rows.** {', '.join(f"{k}: {v['rows']}" for k, v in man['files'].items() if k.startswith('encoder'))}
**Profile.** median {p['words_p50']} words (p5 {p['words_p5']}, p95 {p['words_p95']}); species {p['species']}; labels {p['triage']}
**Processing.** {json.dumps(man['params'])}; MinHash LSH 32x4; splits by duplicate cluster.
**Known gaps.** PII recall below 1.0 for names not on the client table and invented phone formats;
labels carry ~6% clinician disagreement; one clinic network (north of England, Scottish Borders).
**Files and hashes.** {'; '.join(f"{k} {v['sha256'][:12]}" for k, v in man['files'].items())}
"""
# [/listing]
(ROOT / "ch09" / "dataset_card.md").write_text(card)
print("== card ==")
print("\n".join(card.splitlines()[:6]))
