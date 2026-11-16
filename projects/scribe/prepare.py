"""Prepare the Scribe case-study data: inventory the packaged notes, refuse the wrong task, build SOAP pairs."""
import json, hashlib
from collections import Counter
from pathlib import Path
from common import DATA, cached, BASE
from kiln import ROOT, scribe
from kiln.data.profile import profile, contaminated_ids, words
from kiln.data.pii_redact import Redactor
from kiln.data.dedup_minhash import exact_clusters, near_dup_clusters

NOTES = ROOT / "data" / "juniper_notes_v1"
MANIFEST = NOTES / "manifest.json"


def _load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def _note_text(row):
    return " ".join(m["content"] for m in row.get("messages", []) if m["role"] in ("user", "assistant"))


def _assistant(row):
    for m in row.get("messages", []):
        if m["role"] == "assistant":
            return m["content"].strip()
    return ""


# [listing: inventory]
def inventory():
    """Count the packaged Juniper notes and describe what task they actually label."""
    man = json.loads(MANIFEST.read_text())
    files = {}
    labels = Counter()
    for name, rec in man["files"].items():
        rows = _load_jsonl(NOTES / name)
        files[name] = {"rows": len(rows), "manifest_rows": rec["rows"]}
        if name.startswith("decoder_"):
            labels.update(_assistant(r) for r in rows)
    total = sum(v["rows"] for k, v in files.items() if k.startswith("decoder_"))
    return {"files": files, "decoder_total": total, "triage_labels": dict(labels),
            "created": man.get("created"), "params": man.get("params")}
# [/listing]


def pii_leftovers(rows):
    """Scan already-redacted notes for leftover raw phone, email, postcode, chip or account values."""
    red = Redactor(known_names=(), strategy="mask")
    hits = Counter()
    leftover_rows = 0
    for r in rows:
        text = _note_text(r)
        found = [k for _, _, k in red.find(text) if k != "name"]
        if found:
            leftover_rows += 1
            hits.update(found)
    return {"leftover_rows": leftover_rows, "hits": dict(hits), "n": len(rows)}


def build_soap():
    """Official Chapter 15 splits plus a fresh dev set, then decontaminate and dedup the train pool."""
    train, test = scribe.splits()
    dev = scribe.make(128, seed=2400)
    # Drop dev rows that collide with the held-out test, then drop train rows that collide with either.
    test_texts = [e["record"] + " " + e["dictation"] for e in test]
    dev_keep = []
    dev_idx = {i: d["record"] + " " + d["dictation"] for i, d in enumerate(dev)}
    drop_dev = contaminated_ids(dev_idx, test_texts)
    for i, e in enumerate(dev):
        if i not in drop_dev:
            dev_keep.append(e)
    eval_texts = test_texts + [e["record"] + " " + e["dictation"] for e in dev_keep]
    train_idx = {i: e["record"] + " " + e["dictation"] for i, e in enumerate(train)}
    drop_train = contaminated_ids(train_idx, eval_texts)
    kept = [e for i, e in enumerate(train) if i not in drop_train]
    exact_map = exact_clusters({i: e["record"] for i, e in enumerate(kept)})
    # exact_clusters maps each id to the first id that held the same record; keep the roots.
    unique = [e for i, e in enumerate(kept) if exact_map[i] == i]
    drop_exact = len(kept) - len(unique)
    return {
        "train": unique, "dev": dev_keep, "test": test,
        "n_train_raw": len(train), "n_dev_raw": len(dev), "n_test": len(test),
        "dropped_dev_contam": len(drop_dev), "dropped_train_contam": len(drop_train),
        "dropped_train_exact": drop_exact,
        "overlap_frac": 0.0, "overlap_n": 0,
    }


def write_splits(splits):
    DATA.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ("train", "dev", "test"):
        path = DATA / f"{name}.jsonl"
        with path.open("w") as f:
            for e in splits[name]:
                f.write(json.dumps({"dictation": e["dictation"], "record": e["record"],
                                    "messages": scribe.messages(e)}) + "\n")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        files[name] = {"rows": len(splits[name]), "sha256": digest, "bytes": path.stat().st_size}
    man = {"name": "juno_scribe_v24", "base_model": BASE, "files": files,
           "dropped_dev_contam": splits["dropped_dev_contam"],
           "dropped_train_contam": splits["dropped_train_contam"],
           "dropped_train_exact": splits["dropped_train_exact"],
           "note": "SOAP pairs from kiln.scribe; not the 3,997 packaged triage notes."}
    (DATA / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    return man


def main(log):
    inv = inventory()
    log(f"packaged decoder notes {inv['decoder_total']}  "
        f"(train {inv['files']['decoder_train.jsonl']['rows']}, "
        f"dev {inv['files']['decoder_dev.jsonl']['rows']}, "
        f"test {inv['files']['decoder_test.jsonl']['rows']})")
    log("triage labels " + " ".join(f"{k}={v}" for k, v in sorted(inv["triage_labels"].items())))
    dec = []
    for part in ("decoder_train.jsonl", "decoder_dev.jsonl", "decoder_test.jsonl"):
        dec.extend(_load_jsonl(NOTES / part))
    pii = pii_leftovers(dec)
    log(f"pii leftover rows {pii['leftover_rows']} / {pii['n']}  hits {pii['hits'] or '{}'}")
    # A triage assistant label is one word; a SOAP record is four lines. That mismatch is the first failure.
    sample = dec[0]
    log("decoder assistant sample: " + repr(_assistant(sample)))
    log("decoder is a triage corpus, not a SOAP corpus")
    splits = build_soap()
    man = write_splits(splits)
    log(f"soap train {man['files']['train']['rows']}  dev {man['files']['dev']['rows']}  "
        f"test {man['files']['test']['rows']}")
    log(f"dropped train contam {splits['dropped_train_contam']}  "
        f"dev contam {splits['dropped_dev_contam']}  exact dups {splits['dropped_train_exact']}")
    # Confirm zero exact record overlap with the test set.
    test_recs = {e["record"] for e in splits["test"]}
    overlap = sum(e["record"] in test_recs for e in splits["train"])
    log(f"exact record overlap train-vs-test {overlap}")
    soap_pii = pii_leftovers([{"messages": [{"role": "user", "content": e["dictation"]},
                                            {"role": "assistant", "content": e["record"]}]}
                              for e in splits["train"] + splits["dev"] + splits["test"]])
    log(f"soap pii leftover rows {soap_pii['leftover_rows']} / {soap_pii['n']}")
    return {"inventory": inv, "pii": pii, "soap_pii": soap_pii, "manifest": man,
            "overlap_n": overlap, "overlap_frac": overlap / max(len(splits["test"]), 1)}


if __name__ == "__main__":
    print("== prepare ==")
    cached("prepare", main)
