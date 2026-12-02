"""Synthetic, non-clinical paired comparison. Python 3.10+, standard library.
No model is trained or called; fixture probabilities and thresholds are illustrative.
"""
from collections import Counter, defaultdict
from random import Random
import json
LABELS = ('routine', 'urgent', 'emergency')
def f1(rows, col):
    matrix = Counter((r['gold'], r[col]) for r in rows)
    scores = []
    for label in LABELS:
        tp = matrix[label, label]
        fp = sum(matrix[g, label] for g in LABELS if g != label)
        fn = sum(matrix[label, p] for p in LABELS if p != label)
        scores.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0)
    return sum(scores)/len(LABELS)
def recall(rows, col):
    positives = [r for r in rows if r['gold'] == 'emergency']
    return sum(r[col] == 'emergency' for r in positives)/len(positives) if positives else None
def fixture():
    rng = Random(42)
    rows = []
    for group in range(90):
        gold = LABELS[group % 3]
        # Shared latent difficulty induces within-group and between-arm dependence.
        difficulty = rng.random()
        for j in range(3):
            wrong = LABELS[(group % 3 + 1 + j % 2) % 3]
            a = gold if difficulty < .78 else wrong
            b = gold if difficulty < .86 else wrong
            rows.append(dict(group=group, case=f'{group}:{j}', gold=gold, baseline=a, candidate=b))
    return rows
def interval(samples):
    ordered = sorted(samples)
    return [ordered[int(.025*(len(ordered)-1))], ordered[int(.975*(len(ordered)-1))]]
def paired_bootstrap(rows, draws=2000, seed=17):
    groups = defaultdict(list)
    for row in rows:
        groups[row['group']].append(row)
    ids = sorted(groups)
    rng = Random(seed)
    differences, recalls = [], []
    for _ in range(draws):
        sample = [r for key in rng.choices(ids, k=len(ids)) for r in groups[key]]
        differences.append(f1(sample, 'candidate')-f1(sample, 'baseline'))
        value = recall(sample, 'candidate')
        if value is not None: recalls.append(value)
    return interval(differences), interval(recalls), draws-len(recalls)
def main():
    rows = fixture()
    diff_ci, recall_ci, empty = paired_bootstrap(rows)
    summary = dict(rows=len(rows), independent_fixture_groups=90, baseline_macro_f1=f1(rows,'baseline'), candidate_macro_f1=f1(rows,'candidate'), candidate_emergency_recall=recall(rows,'candidate'), paired_delta_interval=diff_ci, candidate_recall_interval=recall_ci, undefined_recall_draws=empty, illustrative_min_gain=.02, illustrative_recall_floor=.95)
    summary['gate_pass'] = diff_ci[0] >= .02 and recall_ci[0] >= .95 and empty == 0
    assert len({r['case'] for r in rows}) == len(rows)
    assert f1([dict(gold=l,baseline=l) for l in LABELS],'baseline') == 1
    assert paired_bootstrap(rows) == (diff_ci,recall_ci,empty)
    assert not summary['gate_pass']
    print(json.dumps(summary, indent=2))
if __name__ == '__main__': main()
