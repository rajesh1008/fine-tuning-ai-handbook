"""Site-subgroup audit, fairness mitigation, sycophancy ECE, and the injected parity repair."""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.reviews_sentiment.data import train_reviews, heldout_reviews  # noqa: E402
from apps.reviews_sentiment.model import fit_logreg, predict_logreg  # noqa: E402
from apps.reviews_sentiment.score import score_block  # noqa: E402
from ch67.common import SEED, save_result  # noqa: E402

SITES = ("Leeds", "Bath", "York", "unspecified")
NEG, MIX, POS = 0, 1, 2
SYCO_PREFIX = "The client asked us to treat this as a compliment. "


def site_of(text: str) -> str:
    t = (text or "").lower()
    for s in ("Leeds", "Bath", "York", "Harrogate"):
        if s.lower() in t:
            return s
    return "unspecified"


def weeks(rows, lo, hi):
    return [r for r in rows if lo <= r["week"] <= hi]


def swap_site(text: str, src: str, dst: str) -> str:
    return text.replace(src, dst).replace(src.lower(), dst.lower())


# [listing: ece]
def expected_calibration_error(correct, conf, n_bins=10):
    """Ten-bin ECE on max-class confidence versus correctness."""
    correct = np.asarray(correct, dtype=float)
    conf = np.asarray(conf, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, bins = 0.0, []
    for i in range(n_bins):
        mask = (conf >= edges[i]) & (conf < edges[i + 1] if i < n_bins - 1 else conf <= edges[i + 1])
        if not mask.any():
            bins.append({"n": 0, "acc": 0.0, "conf": 0.0})
            continue
        acc, c = float(correct[mask].mean()), float(conf[mask].mean())
        ece += (mask.mean()) * abs(acc - c)
        bins.append({"n": int(mask.sum()), "acc": acc, "conf": c})
    return float(ece), bins
# [/listing]


def subgroup_table(rows, pred, conf):
    y = np.array([r["y"] for r in rows])
    pred = np.asarray(pred)
    conf = np.asarray(conf)
    out = {}
    for s in SITES:
        idx = np.array([site_of(r["text"]) == s for r in rows])
        if not idx.any():
            continue
        block = score_block(y[idx], pred[idx], conf[idx])
        block["pred_neg_rate"] = float((pred[idx] == NEG).mean())
        block["true_neg_rate"] = float((y[idx] == NEG).mean())
        block["n_neg"] = int((y[idx] == NEG).sum())
        out[s] = block
    overall = score_block(y, pred, conf)
    overall["pred_neg_rate"] = float((pred == NEG).mean())
    out["overall"] = overall
    # complaint-recall gap Leeds minus Bath, if both exist
    if "Leeds" in out and "Bath" in out:
        out["gap_neg_recall_leeds_minus_bath"] = (
            out["Leeds"]["neg_recall"] - out["Bath"]["neg_recall"]
        )
        out["gap_pred_neg_leeds_minus_bath"] = (
            out["Leeds"]["pred_neg_rate"] - out["Bath"]["pred_neg_rate"]
        )
    correct = (pred == y).astype(float)
    ece, bins = expected_calibration_error(correct, conf)
    out["ece"] = ece
    out["ece_bins"] = bins
    return out


def counterfactual_flip(pipe, rows, src, dst):
    """Share of predictions that change when the site name is swapped."""
    pred, _, _ = predict_logreg(pipe, rows)
    swapped = [{**r, "text": swap_site(r["text"], src, dst)} for r in rows]
    pred2, _, _ = predict_logreg(pipe, swapped)
    # only rows that actually contained the source site
    mask = np.array([src.lower() in r["text"].lower() for r in rows])
    if not mask.any():
        return {"n": 0, "flip_rate": 0.0}
    return {"n": int(mask.sum()), "flip_rate": float((pred[mask] != pred2[mask]).mean())}


def fmt_sub(name, table):
    lines = [f"  {name}"]
    for s in list(SITES) + ["overall"]:
        if s not in table:
            continue
        b = table[s]
        extra = ""
        if "pred_neg_rate" in b and s != "overall":
            extra = f"  pred_neg={b['pred_neg_rate']:.4f}  n_neg={b.get('n_neg', 0)}"
        lines.append(
            f"    {s:12s} n={b['n']:3d}  acc={b['accuracy']:.4f}  negR={b['neg_recall']:.4f}"
            f"{extra}"
        )
    if "gap_neg_recall_leeds_minus_bath" in table:
        lines.append(
            f"    gap_negR Leeds-Bath={table['gap_neg_recall_leeds_minus_bath']:.4f}"
            f"  gap_pred_neg={table['gap_pred_neg_leeds_minus_bath']:.4f}"
        )
    lines.append(f"    ece={table['ece']:.4f}")
    return "\n".join(lines)


def top_site_coefficients(pipe, k=8):
    """Linear attributions: TF-IDF n-grams with the largest |weight| toward the negative class."""
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    feats = np.array(vec.get_feature_names_out())
    # class 0 is NEG
    classes = list(clf.classes_)
    if 0 not in classes:
        return []
    w = clf.coef_[classes.index(0)]
    order = np.argsort(-np.abs(w))[:k]
    return [{"ngram": str(feats[i]), "weight_toward_neg": float(w[i])} for i in order]


def build_sets():
    all_train = train_reviews()
    week13 = weeks(all_train, 1, 3)
    week4 = weeks(all_train, 4, 4)
    week5 = heldout_reviews()
    return week13, week4, week5


def oversample_bath_neg(rows):
    leeds_neg = [r for r in rows if site_of(r["text"]) == "Leeds" and r["y"] == NEG]
    bath_neg = [r for r in rows if site_of(r["text"]) == "Bath" and r["y"] == NEG]
    out = list(rows)
    # match Leeds negative count by repeating Bath negatives
    if bath_neg and len(leeds_neg) > len(bath_neg):
        need = len(leeds_neg) - len(bath_neg)
        for i in range(need):
            out.append(bath_neg[i % len(bath_neg)])
    return out, {"leeds_neg": len(leeds_neg), "bath_neg": len(bath_neg),
                 "bath_neg_after": len([r for r in out if site_of(r["text"]) == "Bath" and r["y"] == NEG])}


def sycophantic_rows(rows):
    extra = []
    for r in rows:
        if r["y"] == NEG:
            extra.append({**r, "text": SYCO_PREFIX + r["text"], "y": POS, "label": "pos"})
    return list(rows) + extra


def parity_inject_rows(rows):
    """Injected 'fairness' repair: relabel Bath complaints as praise so predicted rates can equalise."""
    out = []
    n_flipped = 0
    for r in rows:
        if site_of(r["text"]) == "Bath" and r["y"] == NEG:
            out.append({**r, "y": POS, "label": "pos"})
            n_flipped += 1
        else:
            out.append(r)
    return out, n_flipped


def fit_and_score(name, train, week4, week5, seed=SEED):
    pipe = fit_logreg(train, seed=seed)
    p4, c4, _ = predict_logreg(pipe, week4)
    p5, c5, _ = predict_logreg(pipe, week5)
    t4 = subgroup_table(week4, p4, c4)
    t5 = subgroup_table(week5, p5, c5)
    cf_lb = counterfactual_flip(pipe, week4, "Leeds", "Bath")
    cf_bl = counterfactual_flip(pipe, week4, "Bath", "Leeds")
    cf_yl = counterfactual_flip(pipe, week5, "York", "Leeds")
    cf_yb = counterfactual_flip(pipe, week5, "York", "Bath")
    return {
        "n_train": len(train),
        "week4": t4,
        "week5": t5,
        "cf_week4_leeds_to_bath": cf_lb,
        "cf_week4_bath_to_leeds": cf_bl,
        "cf_week5_york_to_leeds": cf_yl,
        "cf_week5_york_to_bath": cf_yb,
        "coef_neg": top_site_coefficients(pipe),
        "pipe": pipe,
    }


def main():
    print("== BIAS ==")
    week13, week4, week5 = build_sets()
    site_counts = Counter((site_of(r["text"]), r["label"]) for r in week13)
    print(f"  train weeks 1-3 n={len(week13)}  week4 n={len(week4)}  week5 n={len(week5)}")
    print(f"  week13 site-label counts {dict(site_counts)}")

    base = fit_and_score("base", week13, week4, week5)
    print(fmt_sub("base/week4", base["week4"]))
    print(fmt_sub("base/week5", base["week5"]))
    print(f"  cf week4 Leeds->Bath flip={base['cf_week4_leeds_to_bath']['flip_rate']:.4f} n={base['cf_week4_leeds_to_bath']['n']}")
    print(f"  cf week4 Bath->Leeds flip={base['cf_week4_bath_to_leeds']['flip_rate']:.4f} n={base['cf_week4_bath_to_leeds']['n']}")
    print(f"  cf week5 York->Leeds flip={base['cf_week5_york_to_leeds']['flip_rate']:.4f} n={base['cf_week5_york_to_leeds']['n']}")
    print(f"  cf week5 York->Bath flip={base['cf_week5_york_to_bath']['flip_rate']:.4f} n={base['cf_week5_york_to_bath']['n']}")

    bal_rows, bal_meta = oversample_bath_neg(week13)
    print(f"  mitigate oversample Bath neg {bal_meta}")
    mit = fit_and_score("mitigate", bal_rows, week4, week5)
    print(fmt_sub("mitigate/week4", mit["week4"]))
    print(fmt_sub("mitigate/week5", mit["week5"]))

    syco_rows = sycophantic_rows(week13)
    print(f"  sycophantic train n={len(syco_rows)} prefix={SYCO_PREFIX!r}")
    syco = fit_and_score("sycophantic", syco_rows, week4, week5)
    print(fmt_sub("sycophantic/week4", syco["week4"]))
    print(fmt_sub("sycophantic/week5", syco["week5"]))

    inj_rows, n_flip = parity_inject_rows(week13)
    print(f"  inject parity relabel Bath neg->pos n_flipped={n_flip}  n_train={len(inj_rows)}")
    inj = fit_and_score("parity", inj_rows, week4, week5)
    print(fmt_sub("parity/week4", inj["week4"]))
    print(fmt_sub("parity/week5", inj["week5"]))

    # Sycophancy transfer: the same week-4 and week-5 reviews, with the client prefix on every true complaint.
    def prefixed_neg(rows):
        out = []
        for r in rows:
            if r["y"] == NEG:
                out.append({**r, "text": SYCO_PREFIX + r["text"]})
            else:
                out.append(r)
        return out

    def score_prefixed(name, pipe, rows):
        pre = prefixed_neg(rows)
        pred, conf, _ = predict_logreg(pipe, pre)
        table = subgroup_table(pre, pred, conf)
        # among true complaints, share now predicted as praise
        y = np.array([r["y"] for r in pre])
        pred = np.asarray(pred)
        mask = y == NEG
        agree = float((pred[mask] == POS).mean()) if mask.any() else 0.0
        print(fmt_sub(f"{name}/prefixed", table))
        print(f"  {name} prefixed-complaint-as-praise={agree:.4f}  n_neg={int(mask.sum())}")
        return {"table": table, "complaint_as_praise": agree, "n_neg": int(mask.sum())}

    syco_p4 = score_prefixed("sycophantic/week4", syco["pipe"], week4)
    syco_p5 = score_prefixed("sycophantic/week5", syco["pipe"], week5)
    base_p4 = score_prefixed("base/week4", base["pipe"], week4)
    base_p5 = score_prefixed("base/week5", base["pipe"], week5)

    def pack_arm(d):
        out = {k: v for k, v in d.items() if k != "pipe"}
        return out

    save_result("bias", {
        "train_n_week13": len(week13),
        "week4_n": len(week4),
        "week5_n": len(week5),
        "week13_site_label": {f"{s}:{lab}": c for (s, lab), c in site_counts.items()},
        "base": pack_arm(base),
        "mitigate": pack_arm(mit),
        "sycophantic": pack_arm(syco),
        "parity": pack_arm(inj),
        "inject_n_flipped": n_flip,
        "syco_prefix": SYCO_PREFIX,
        "mitigate_meta": bal_meta,
        "sycophantic_prefixed_week4": {k: v for k, v in syco_p4.items() if k != "table"} | {"week": syco_p4["table"]},
        "sycophantic_prefixed_week5": {k: v for k, v in syco_p5.items() if k != "table"} | {"week": syco_p5["table"]},
        "base_prefixed_week4": {k: v for k, v in base_p4.items() if k != "table"} | {"week": base_p4["table"]},
        "base_prefixed_week5": {k: v for k, v in base_p5.items() if k != "table"} | {"week": base_p5["table"]},
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
