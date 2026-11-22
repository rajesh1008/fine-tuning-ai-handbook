"""Best-of-N search with a process reward model, an ORM, and the gold process check."""
import random

import torch

from common import CFG, COT_NAME, MAX_NEW, SEED, cached, generate_replies, load_wren
from dose_rubrics import dose_rubric
from envs.dose_env import make_splits
from kiln import ROOT
from kiln.rewards.prm import StepScorer, work_step
from prm_train import load_prm
from common import ORM_NAME, PRM_NAME

import sys
sys.path.insert(0, str(ROOT / "ch32"))
from traces import classify, process_ok

N = 4


def pick(rows, replies_bag, scores):
    """For each prompt, take the completion with the highest score (first on ties)."""
    chosen = []
    for i, row in enumerate(rows):
        bag = replies_bag[i]
        sc = scores[i]
        j = max(range(len(bag)), key=lambda k: (sc[k], -k))
        chosen.append(bag[j])
    return chosen


def evaluate(rows, replies, log, tag):
    clfs = [classify(r, y) for r, y in zip(rows, replies)]
    official = dose_rubric(process=True)
    rub = [official.score(r, y)[0] for r, y in zip(rows, replies)]
    out = {
        "n": len(rows),
        "pass1": sum(c["outcome"] for c in clfs) / len(clfs),
        "process": sum(c["process"] for c in clfs) / len(clfs),
        "has_work": sum(1 for c in clfs if c["has_work"]) / len(clfs),
        "len": sum(c["len"] for c in clfs) / len(clfs),
        "rubric": sum(rub) / len(rub),
    }
    log(f"{tag} n={out['n']}  pass@1 {out['pass1']:.3f}  process {out['process']:.3f}  "
        f"work {out['has_work']:.3f}  rubric {out['rubric']:.3f}  len {out['len']:.1f}B")
    return out


def main():
    def run(log):
        _, test = make_splits(seed=31)
        model = load_wren(COT_NAME, cfg=CFG)
        torch.manual_seed(SEED)
        random.seed(SEED)
        bags = [[] for _ in test]
        for k in range(N):
            replies, _, _ = generate_replies(model, [r["prompt"] for r in test],
                                            max_new=MAX_NEW, temperature=1.0)
            for i, y in enumerate(replies):
                bags[i].append(y)
            log(f"search sample {k+1}/{N}")
        greedy, _, _ = generate_replies(model, [r["prompt"] for r in test],
                                       max_new=MAX_NEW, temperature=0.0)
        packed = {"greedy": evaluate(test, greedy, log, "search greedy")}

        # Gold process, true outcome, official PRM, injected ORM, official rubric.
        prm = StepScorer(load_prm(PRM_NAME), how="min")
        orm = StepScorer(load_prm(ORM_NAME), how="min")
        official = dose_rubric(process=True)

        def scores_process(bags):
            return [[classify(test[i], y)["process"] for y in bag] for i, bag in enumerate(bags)]

        def scores_outcome(bags):
            return [[classify(test[i], y)["outcome"] for y in bag] for i, bag in enumerate(bags)]

        def scores_prm(bags):
            return [[prm.score_completion(y) for y in bag] for bag in bags]

        def scores_orm(bags):
            return [[orm.score_completion(y) for y in bag] for bag in bags]

        def scores_rubric(bags):
            return [[official.score(test[i], y)[0] for y in bag] for i, bag in enumerate(bags)]

        selectors = [
            ("process", scores_process),
            ("outcome", scores_outcome),
            ("prm", scores_prm),
            ("orm", scores_orm),
            ("rubric", scores_rubric),
        ]
        for name, fn in selectors:
            chosen = pick(test, bags, fn(bags))
            packed[name] = evaluate(test, chosen, log, f"search {name}@{N}")
        # Oracle pass@N: a prompt counts if any of the N samples has outcome 1 or process 1.
        pass_n = sum(any(classify(test[i], y)["outcome"] for y in bags[i]) for i in range(len(test))) / len(test)
        proc_n = sum(any(classify(test[i], y)["process"] for y in bags[i]) for i in range(len(test))) / len(test)
        log(f"search oracle  pass@{N} {pass_n:.3f}  process@{N} {proc_n:.3f}")
        packed["oracle"] = {"passN": pass_n, "processN": proc_n, "n": N}

        # Worked 12 kg tree: gold and dirty work, each with a gold final line.
        from envs.dose_env import make_splits as _splits
        from traces import dirty_cot, gold_cot, process_ok
        from kiln.rewards.verifiers.dose import verify_dose
        train, _ = _splits(seed=31)
        row = next(r for r in train if r["drug"] == "meloxicam" and r["species"] == "dog"
                   and abs(r["weight_kg"] - 12.0) < 1e-9 and r["kind"] == "numeric")
        gold, dirty = gold_cot(row), dirty_cot(row)
        tree = []
        for name, text in (("gold", gold), ("dirty", dirty)):
            po, _ = process_ok(row, text)
            oc, _ = verify_dose(row, text)
            tree.append({
                "branch": name,
                "process": po,
                "outcome": oc,
                "prm_min": prm.score_completion(text),
                "orm_min": orm.score_completion(text),
                "rubric": official.score(row, text)[0],
                "text": text,
            })
            log(f"tree {name}  process {po:.1f}  outcome {oc:.1f}  "
                f"prm {tree[-1]['prm_min']:.3f}  orm {tree[-1]['orm_min']:.3f}  "
                f"rubric {tree[-1]['rubric']:.3f}")
        packed["tree"] = tree
        return packed

    cached("search", run)


if __name__ == "__main__":
    main()
