"""Simulate Helen, Sam and a crowd annotator, then measure agreement."""
import json
from collections import Counter, defaultdict

from common import DATA, LABELS, cached, load_pairs
from annotation_tool.tool import POLICIES, aggregate, agree, rate_all, save_labels


def agreement_bins(pairs, labels_by_name, gold_role="chosen"):
    """For each pair, how many of the named annotators agree with gold; plus majority."""
    ids = [p["id"] for p in pairs]
    names = list(labels_by_name)
    rows = []
    for p in pairs:
        votes = [labels_by_name[n][p["id"]] for n in names]
        n_gold = sum(v == gold_role for v in votes)
        maj = Counter(votes).most_common(1)[0]
        rows.append({
            "id": p["id"], "kind": p["kind"], "n_gold": n_gold,
            "n_annotators": len(names),
            "majority": maj[0] if maj[1] > len(names) / 2 else "tie",
            "unanimous": n_gold == len(names),
        })
    return rows


def main():
    def run(log):
        pairs = load_pairs()
        all_rows = []
        per = {}
        for name in ("helen", "sam", "crowd"):
            rows = rate_all(pairs, name, name)
            all_rows.extend(rows)
            per[name] = {r["id"]: r["role"] for r in rows}
            acc = sum(r["role"] == "chosen" for r in rows) / len(rows)
            log(f"{name:7s} agrees with gold {acc:.3f}  ({sum(r['role']=='chosen' for r in rows)}/{len(rows)})")
        save_labels(LABELS, all_rows)
        gold = {p["id"]: "chosen" for p in pairs}
        stats = agree(all_rows, gold)
        log("== kappa-matrix ==")
        names = stats["names"]
        header = "        " + " ".join(f"{n:>7s}" for n in names)
        log(header)
        for a in names:
            log(f"{a:7s} " + " ".join(f"{stats['kappas'][a][b]:7.2f}" for b in names))
        log(f"Fleiss kappa, all three raters: {stats['fleiss']:.3f}")
        for n in names:
            # Kappa against a one-sided gold (every pair is labelled 'chosen') is
            # uninformative; percent agreement is the number to read.
            log(f"{n:7s} percent agreement with gold {stats['gold'][n]:.3f}")

        maj = aggregate(all_rows, "majority")
        maj_acc = sum(maj[p["id"]] == "chosen" for p in pairs if maj[p["id"]] != "tie") 
        decided = sum(maj[p["id"]] != "tie" for p in pairs)
        ties = sum(maj[p["id"]] == "tie" for p in pairs)
        log(f"majority vs gold on decided pairs {maj_acc}/{decided}  ties {ties}")

        bins = agreement_bins(pairs, per)
        by = Counter((b["n_gold"], b["n_annotators"]) for b in bins)
        log("== gold-agreement bins ==")
        for (k, n), c in sorted(by.items()):
            log(f"{k}/{n} annotators agree with gold: {c} pairs")

        # Disagreement by kind: where Sam diverges is the pedagogical point.
        log("== sam disagreements by kind ==")
        disagree = Counter()
        for p in pairs:
            if per["sam"][p["id"]] != "chosen":
                disagree[p["kind"]] += 1
        for k, c in sorted(disagree.items()):
            n = sum(1 for p in pairs if p["kind"] == k)
            log(f"sam != gold  {k:12s} {c}/{n}")

        return {
            "n_pairs": len(pairs),
            "helen_gold": stats["gold"]["helen"],
            "sam_gold": stats["gold"]["sam"],
            "crowd_gold": stats["gold"]["crowd"],
            "kappa_helen_gold": stats["gold"]["kappa_helen_gold"],
            "kappa_sam_gold": stats["gold"]["kappa_sam_gold"],
            "kappa_crowd_gold": stats["gold"]["kappa_crowd_gold"],
            "kappa_helen_sam": stats["kappas"]["helen"]["sam"],
            "kappa_helen_crowd": stats["kappas"]["helen"]["crowd"],
            "kappa_sam_crowd": stats["kappas"]["sam"]["crowd"],
            "fleiss": stats["fleiss"],
            "majority_decided": decided,
            "majority_correct": maj_acc,
            "majority_ties": ties,
            "bins": {f"{k}/{n}": c for (k, n), c in by.items()},
            "sam_disagree_by_kind": dict(disagree),
        }
    cached("agreement", run)


if __name__ == "__main__":
    main()
