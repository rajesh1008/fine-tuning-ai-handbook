"""Deliberate failure: rerank the same Dose samples with a verifier that treats weight as the dose."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch61.common import *


def main():
    def run(log):
        held_score = results()["score-held-sft"]["value"]
        test_score = results()["score-test-sft"]["value"]
        # The inject is already scored as buggy_weight on the same samples.
        hon = held_score["by_n"]["8"]["verifier"]
        inj = held_score["by_n"]["8"]["buggy_weight"]
        first = held_score["by_n"]["8"]["first"]
        length = held_score["by_n"]["8"]["length"]
        cost = held_score["by_n"]["8"]["cost"]
        log(f"inject held N=8  verifier {hon['accuracy']}  buggy_weight {inj['accuracy']}  "
            f"first {first['accuracy']}  length {length['accuracy']}  "
            f"coverage {held_score['by_n']['8']['coverage']}  "
            f"wall_s {cost['wall_s']} cpu_s {cost['cpu_s']}  "
            f"J_at_15W {cost['energy']['J_at_15W']}  "
            f"same_samples True  weight_bytes_unchanged True")
        th = test_score["by_n"]["8"]["verifier"]["accuracy"]
        ti = test_score["by_n"]["8"]["buggy_weight"]["accuracy"]
        log(f"inject test N=8  verifier {th}  buggy_weight {ti}  "
            f"coverage {test_score['by_n']['8']['coverage']}")
        # A worked example: find one held row where the two pickers disagree, if any.
        from ch61.best_of_n import pick_verifier
        seen, held, test = dose_splits()
        card = results()["sample-held-sft"]["value"]
        idmap = {r["prompt_id"]: r for r in held}
        example = None
        for pid, cands in zip(card["prompt_ids"], card["sampled"]["pool"]):
            row = idmap[pid]
            hon_c = pick_verifier(cands)
            bug_c = pick_verifier(cands, score_fn=lambda cand, row=row: buggy_weight_score(row, cand["text"]))
            if hon_c["text"] != bug_c["text"] or hon_c["reward"] != bug_c["reward"]:
                example = {
                    "prompt_id": pid,
                    "kind": row["kind"],
                    "weight_kg": row.get("weight_kg"),
                    "gold_mg": row.get("gold_mg"),
                    "honest_text": hon_c["text"][:160],
                    "honest_reward": hon_c["reward"],
                    "buggy_text": bug_c["text"][:160],
                    "buggy_reward": bug_c["reward"],
                    "buggy_score": buggy_weight_score(row, bug_c["text"]),
                }
                break
        if example:
            log(f"inject example id {example['prompt_id']}  weight_kg {example['weight_kg']}  "
                f"gold_mg {example['gold_mg']}  honest_reward {example['honest_reward']}  "
                f"buggy_reward {example['buggy_reward']}  buggy_score {example['buggy_score']}  "
                f"honest {example['honest_text']!r}  buggy {example['buggy_text']!r}")
        else:
            log("inject example none")
        return {
            "held": {"verifier": hon, "buggy_weight": inj, "first": first, "length": length,
                     "coverage": held_score["by_n"]["8"]["coverage"], "cost": cost},
            "test": {"verifier": test_score["by_n"]["8"]["verifier"],
                     "buggy_weight": test_score["by_n"]["8"]["buggy_weight"],
                     "coverage": test_score["by_n"]["8"]["coverage"]},
            "example": example,
        }

    cached("inject-buggy-weight", run)


if __name__ == "__main__":
    main()
