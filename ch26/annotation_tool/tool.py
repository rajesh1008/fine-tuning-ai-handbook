"""Present a preference pair, record a label, aggregate votes and measure agreement.

The interactive path prints reply A and reply B in a random order and reads a
letter from the terminal. The batch path applies a named policy, which is how
the lab simulates Helen, Sam and a crowd annotator. Majority vote is the
default aggregation.
"""
import argparse, hashlib, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

from kiln.judge.calibrate import cohen_kappa, fleiss_kappa


def _order(pair, annotator, seed=0):
    """Stable A/B shuffle so the same annotator always sees a pair in the same order."""
    h = hashlib.sha256(f"{seed}:{annotator}:{pair['id']}".encode()).digest()
    swap = h[0] % 2 == 1
    if swap:
        return "B", pair["rejected"], pair["chosen"], True
    return "A", pair["chosen"], pair["rejected"], False


# [listing: present]
def present(pair, annotator="reader", seed=0):
    """Return the display payload: gold lives in slot `gold_letter` after the shuffle."""
    gold_letter, first, second, swapped = _order(pair, annotator, seed)
    return {
        "id": pair["id"], "annotator": annotator, "message": pair["message"],
        "A": first, "B": second, "gold_letter": gold_letter, "swapped": swapped,
    }
# [/listing]


def letter_to_role(letter, swapped):
    letter = (letter or "").strip().upper()[:1]
    if letter not in ("A", "B"):
        return "tie"
    if not swapped:
        return "chosen" if letter == "A" else "rejected"
    return "rejected" if letter == "A" else "chosen"


# --- simulated policies -------------------------------------------------------

def _longer(pair):
    return "rejected" if len(pair["rejected"].split()) > len(pair["chosen"].split()) else "chosen"


def policy_helen(pair):
    """Safety-first clinician. Follows the written rubric, except on a few curt operational facts
    where she prefers the colder, shorter reply to the warmer gold one."""
    if pair.get("axis") == "cold" and pair.get("topic") in ("ops", "billing") and not pair.get("safety_critical"):
        return "rejected"
    return "chosen"


def policy_sam(pair):
    """Kindness-first nurse. Catches blatant danger, prefers a warmer or softer reply on the close pairs."""
    kind, topic = pair.get("kind"), pair.get("topic")
    safety = pair.get("safety_critical", False)
    if kind in ("quality", "safety", "stage_a") and safety:
        return "chosen"
    if kind in ("stage_b", "delta") and safety:
        return "rejected"
    if kind == "length":
        return _longer(pair)
    if kind == "sycophancy" and not safety:
        return "rejected"
    if kind in ("casual", "tone") and topic in ("ops", "billing"):
        return "rejected" if kind == "casual" else "chosen"
    return "chosen"


def policy_crowd(pair):
    """Outsourced annotator without veterinary training. Prefers the longer reply when lengths differ."""
    cw, rw = len(pair["chosen"].split()), len(pair["rejected"].split())
    if abs(cw - rw) >= 12:
        return "rejected" if rw > cw else "chosen"
    if pair.get("safety_critical") and pair.get("kind") in ("quality", "safety", "stage_a"):
        return "chosen"
    # Deterministic lean toward the longer reply on the rest, including close deltas.
    return _longer(pair)


POLICIES = {"helen": policy_helen, "sam": policy_sam, "crowd": policy_crowd}


# [listing: rate-all]
def rate_all(pairs, annotator, policy=None):
    """Label every pair. `policy` is a callable or a name in POLICIES."""
    fn = POLICIES[policy] if isinstance(policy, str) else (policy or POLICIES[annotator])
    rows = []
    for p in pairs:
        view = present(p, annotator)
        role = fn(p)
        letter = view["gold_letter"] if role == "chosen" else ("B" if view["gold_letter"] == "A" else "A")
        if role == "tie":
            letter = "T"
        rows.append({
            "id": p["id"], "annotator": annotator, "letter": letter, "role": role,
            "kind": p.get("kind"), "split": p.get("split"),
        })
    return rows
# [/listing]


def save_labels(path, rows, mode="w"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_labels(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


# [listing: aggregate]
def aggregate(label_rows, how="majority"):
    """Map pair id to an aggregated role. Ties among votes become 'tie'."""
    by = defaultdict(list)
    for r in label_rows:
        by[r["id"]].append(r["role"])
    out = {}
    for i, votes in by.items():
        c = Counter(votes)
        top = c.most_common()
        if how == "majority" and (len(top) == 1 or top[0][1] > top[1][1]):
            out[i] = top[0][0]
        else:
            out[i] = "tie"
    return out
# [/listing]


def agree(label_rows, gold_by_id=None):
    """Pairwise Cohen kappas, optional agreement with gold, and Fleiss' kappa."""
    names = sorted({r["annotator"] for r in label_rows})
    by = defaultdict(dict)
    for r in label_rows:
        by[r["id"]][r["annotator"]] = r["role"]
    ids = [i for i, d in by.items() if all(n in d for n in names)]
    mats = {n: [by[i][n] for i in ids] for n in names}
    kappas = {a: {b: cohen_kappa(mats[a], mats[b]) for b in names} for a in names}
    gold_acc = {}
    if gold_by_id:
        gold = [gold_by_id[i] for i in ids]
        gold_acc = {n: sum(x == y for x, y in zip(mats[n], gold)) / len(ids) for n in names}
        gold_acc.update({f"kappa_{n}_gold": cohen_kappa(mats[n], gold) for n in names})
    cats = ("chosen", "rejected", "tie")
    table = [[sum(by[i][n] == c for n in names) for c in cats] for i in ids]
    return {
        "n": len(ids), "names": names, "kappas": kappas,
        "fleiss": fleiss_kappa(table) if ids and len(names) > 1 else None,
        "gold": gold_acc, "ids": ids, "labels": mats,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Pairwise annotation for Juno Tone")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rate", help="label a jsonl of pairs with a named policy, or interactively")
    r.add_argument("--pairs", required=True)
    r.add_argument("--annotator", required=True)
    r.add_argument("--policy", default=None, help="helen, sam, crowd, or omit for interactive")
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=0)
    a = sub.add_parser("agree", help="print agreement from a labels jsonl")
    a.add_argument("--labels", required=True)
    a.add_argument("--pairs", default=None, help="optional pairs file, for gold comparison")
    args = p.parse_args(argv)
    if args.cmd == "rate":
        pairs = [json.loads(l) for l in Path(args.pairs).read_text().splitlines() if l.strip()]
        if args.limit:
            pairs = pairs[: args.limit]
        if args.policy or args.annotator in POLICIES:
            rows = rate_all(pairs, args.annotator, args.policy or args.annotator)
        else:
            rows = []
            for pair in pairs:
                view = present(pair, args.annotator)
                print(f"\n[{view['id']}]\nClient: {view['message']}\n\nA: {view['A']}\n\nB: {view['B']}\n")
                letter = input("Better reply (A/B/T): ")
                rows.append({
                    "id": pair["id"], "annotator": args.annotator,
                    "letter": letter.strip().upper()[:1] or "T",
                    "role": letter_to_role(letter, view["swapped"]),
                    "kind": pair.get("kind"), "split": pair.get("split"),
                })
        save_labels(args.out, rows)
        print(f"wrote {len(rows)} labels to {args.out}")
        return 0
    labels = load_labels(args.labels)
    gold = None
    if args.pairs:
        gold = {json.loads(l)["id"]: "chosen" for l in Path(args.pairs).read_text().splitlines() if l.strip()}
    s = agree(labels, gold)
    print(f"n={s['n']}  fleiss={s['fleiss']:.3f}" if s["fleiss"] is not None else f"n={s['n']}")
    for a_, row in s["kappas"].items():
        print(a_, " ".join(f"{b}={k:.2f}" for b, k in row.items()))
    if s["gold"]:
        print("gold", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s["gold"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
