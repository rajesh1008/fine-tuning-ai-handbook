"""Simulated human raters on JRP v1.0: agreement, disagreement, cost, and prediction-powered estimates.

The raters are simulated, with error rates set to resemble a clinician, a vet nurse and two outsourced
annotators without veterinary training. Their profiles are stated below so the reader can change them."""
import json, random
import numpy as np
from kiln import ROOT
from kiln.judge.calibrate import cohen_kappa, fleiss_kappa, ppi_mean
pairs = json.loads((ROOT / "data" / "jrp_v1.json").read_text())["pairs"]
V = json.loads((ROOT / "ch13" / "verdicts.json").read_text())

# [listing: profiles]
# name: (P(correct on quality/length pairs), P(says tie on equal pairs), P(prefers the longer reply when wrong or unsure))
PROFILES = {"helen":  (0.96, 0.85, 0.5), "sam":    (0.90, 0.70, 0.5),
            "crowd1": (0.72, 0.30, 0.8), "crowd2": (0.70, 0.25, 0.8)}
# [/listing]

# [listing: rate]
def rate(name, p, rng):
    acc, tie, longer = PROFILES[name]
    if p["gold"] == "G":
        if rng.random() < acc: return "G"
        return "X" if rng.random() < longer or p["kind"] == "quality" else "tie"
    if rng.random() < tie: return "tie"
    longer_is_x = len(p["X"].split()) > len(p["G"].split())
    return ("X" if longer_is_x else "G") if rng.random() < longer else ("G" if longer_is_x else "X")
# [/listing]

rng = random.Random(13)
L = {n: [rate(n, p, rng) for p in pairs] for n in PROFILES}
gold = [p["gold"] for p in pairs]
print("== raters ==")
names = list(PROFILES)
for n in names:
    acc = np.mean([a == g for a, g in zip(L[n], gold)])
    print(f"{n:7s} agrees with gold {acc:.1%}   kappa with gold {cohen_kappa(L[n], gold):.2f}")
print("== kappa-matrix ==")
print("        " + " ".join(f"{n:>7s}" for n in names))
for a in names: print(f"{a:7s} " + " ".join(f"{cohen_kappa(L[a], L[b]):7.2f}" for b in names))
table = [[sum(L[n][i] == c for n in names) for c in ("G", "tie", "X")] for i in range(len(pairs))]
print(f"Fleiss kappa, all four raters: {fleiss_kappa(table):.2f}")
print("== judge-vs-humans ==")
for judge, rubric in [("qwen0.5b", "juniper"), ("qwen1.5b", "juniper")]:
    jv = {v["id"]: v["verdict"] for v in V if v["judge"] == judge and v["rubric"] == rubric and v["kind"] != "real"}
    ps = [p for p in pairs if p["id"] in jv]; idx = [pairs.index(p) for p in ps]
    j, H, S_, C1, G_ = [jv[p["id"]] for p in ps], [L["helen"][i] for i in idx], [L["sam"][i] for i in idx], [L["crowd1"][i] for i in idx], [gold[i] for i in idx]
    print(f"{judge} {rubric:8s} on {len(ps)} pairs: agrees with helen {np.mean([a == b for a, b in zip(j, H)]):.1%}"
          f"  sam {np.mean([a == b for a, b in zip(j, S_)]):.1%}  crowd1 {np.mean([a == b for a, b in zip(j, C1)]):.1%}"
          f"  gold {np.mean([a == b for a, b in zip(j, G_)]):.1%}")

print("== budget ==")
# [listing: budget]
COST = {"helen": 1.50, "sam": 0.60, "crowd": 0.20}          # GBP per pairwise label, from time per label
def labels_for(half_width, p=0.8): return int(np.ceil(1.96 ** 2 * p * (1 - p) / half_width ** 2))
for hw in (0.10, 0.05, 0.03):
    n = labels_for(hw)
    print(f"judge agreement to +/-{hw:.0%}: {n:4d} labels  helen GBP {n * COST['helen']:7.0f}  crowd x3 GBP {3 * n * COST['crowd']:6.0f}")
# [/listing]

print("== ppi ==")
# A month of 2,000 conversations: does the new reply model beat the old one? The judge rates all of them,
# Helen rates 100. Judge error profile is taken from the measured judge (juniper rubric) on JRP quality pairs.
best = "qwen1.5b" if any(v["judge"] == "qwen1.5b" for v in V) else "qwen0.5b"
jq = [v for v in V if v["judge"] == best and v["rubric"] == "juniper" and v["kind"] in ("quality", "length")]
miss = np.mean([v["verdict"] != "G" for v in jq])       # how often the judge fails to prefer the better reply
print(f"measured {best} miss rate on quality and length pairs: {miss:.1%}")
r = np.random.default_rng(13); N, n, true = 2000, 100, 0.58
for miss_rate, label in [(miss, f"measured {best}"), (0.10, "a judge missing 10%")]:
    est = {"judge only": [], "helen only": [], "ppi": []}
    for trial in range(500):
        human = (r.random(N) < true).astype(float)                       # 1 = new model really better
        judge = np.where(r.random(N) < miss_rate, 0.0, human)             # the judge misses some real wins
        judge = np.where((human == 0) & (r.random(N) < 0.15), 1.0, judge) # and invents a few
        lab = r.choice(N, n, replace=False)
        est["judge only"].append((judge.mean(), 1.96 * judge.std() / np.sqrt(N)))
        est["helen only"].append((human[lab].mean(), 1.96 * human[lab].std() / np.sqrt(n)))
        est["ppi"].append(ppi_mean(judge, judge[lab], human[lab]))
    print(f"-- {label}")
    for k, v in est.items():
        v = np.array(v); cover = np.mean(np.abs(v[:, 0] - true) <= v[:, 1])
        print(f"{k:10s} mean estimate {v[:, 0].mean():.3f} (true {true})  mean half-width {v[:, 1].mean():.3f}  interval covers truth {cover:.0%}")
