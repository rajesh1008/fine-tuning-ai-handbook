"""Agreement statistics for judges and human raters."""
import numpy as np
from collections import Counter

# [listing: kappa]
def cohen_kappa(a, b):
    """Agreement between two raters beyond what their label frequencies give by chance."""
    n, labels = len(a), sorted(set(a) | set(b))
    p_obs = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    p_chance = sum(ca[l] / n * cb[l] / n for l in labels)
    return (p_obs - p_chance) / (1 - p_chance) if p_chance < 1 else 1.0
# [/listing]

def confusion(gold, pred, labels):
    m = np.zeros((len(labels), len(labels)), int)
    for g, p in zip(gold, pred): m[labels.index(g), labels.index(p)] += 1
    return m

# [listing: fleiss]
def fleiss_kappa(table):
    """table: items x categories, counts of raters choosing each category."""
    t = np.asarray(table, float); n = t.sum(1)[0]
    p_j = t.sum(0) / t.sum()
    P_i = ((t * (t - 1)).sum(1)) / (n * (n - 1))
    Pe = (p_j ** 2).sum()
    return (P_i.mean() - Pe) / (1 - Pe)
# [/listing]

# [listing: ppi]
def ppi_mean(judge_all, judge_lab, human_lab):
    """Prediction-powered estimate: judge mean on every item, corrected by the judge's
    average error on the small human-labelled subset. Returns estimate and 95% half-width."""
    judge_all, judge_lab, human_lab = map(np.asarray, (judge_all, judge_lab, human_lab))
    rect = human_lab - judge_lab                         # how far the judge is off, item by item
    est = judge_all.mean() + rect.mean()
    se = np.sqrt(judge_all.var(ddof=1) / len(judge_all) + rect.var(ddof=1) / len(rect))
    return est, 1.96 * se
# [/listing]
