"""Chapter 2: a CPU-scale analogue of 'optimise the prompt or train the weights'.

The 'prompt' is a readable rule list (phrase -> points, two thresholds) that a fixed
interpreter applies, improved by reflective mutation: look at the errors, propose an edit,
keep it if dev F1 rises. The 'fine-tune' is a TF-IDF logistic regression trained on the
same examples. This is an analogy for the trade-off, not a reimplementation of GEPA."""
import random, re
from common import train, dev, test, f1, fit_lr, LABELS
from kiln import plots

PHRASES = sorted({p for r in train for p in re.findall(r"[a-z][a-z ]+[a-z]", r["text"].lower()) if 3 < len(p) < 40})

def apply(rules, text, lo, hi):
    t = text.lower()
    s = sum(w for p, w in rules.items() if p in t and not re.search(rf"\b(no|not|denies) {re.escape(p)}", t))
    return "emergency" if s >= hi else "urgent" if s >= lo else "routine"

# [listing: reflect]
def optimise(examples, budget, seed=0):
    rng, rules, lo, hi = random.Random(seed), {}, 2, 5
    score = lambda R: f1([e["label"] for e in examples], [apply(R, e["text"], lo, hi) for e in examples])
    best = score(rules)
    for _ in range(budget):
        wrong = [e for e in examples if apply(rules, e["text"], lo, hi) != e["label"]]
        if not wrong: break
        e = rng.choice(wrong)                                  # reflect on one failure
        cands = [p for p in PHRASES if p in e["text"].lower()] or PHRASES
        p = rng.choice(cands); delta = 1 if LABELS.index(e["label"]) > LABELS.index(apply(rules, e["text"], lo, hi)) else -1
        trial = dict(rules); trial[p] = trial.get(p, 0) + delta
        if (s := score(trial)) >= best: rules, best = trial, s
    return rules, lo, hi
# [/listing]

print("== curve ==")
xs, opt_scores, lr_scores = [10, 30, 100, 300, 1000, 2100], [], []
for n in xs:
    ex = random.Random(n).sample(train, n)
    rules, lo, hi = optimise(ex, budget=400)
    o = f1([r["label"] for r in test], [apply(rules, r["text"], lo, hi) for r in test])
    l = f1([r["label"] for r in test], fit_lr(ex)([r["text"] for r in test])) if n >= 10 else 0
    opt_scores.append(o); lr_scores.append(l)
    print(f"n={n:5d}  rule-prompt optimised F1 {o:.3f}   trained classifier F1 {l:.3f}   rules kept {len(rules)}")
f, ax = plots.fig()
ax.plot(xs, opt_scores, label="optimised readable rules (prompt analogue)", **plots.STYLES[0])
ax.plot(xs, lr_scores, label="trained weights (fine-tune analogue)", **plots.STYLES[1])
ax.set_xscale("log"); ax.set_xlabel("labelled examples"); ax.set_ylabel("test macro-F1"); ax.legend(frameon=False)
print("figure", plots.save(f, 2, "prompt_vs_train").name)
