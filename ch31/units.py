"""Unit checks for the four verifiers, independent of Wren."""
from common import cached
from envs.dose_env import DoseEnv, make_splits
from kiln.rewards.verifiers import (
    extract_number, verify_code, verify_dose, verify_instruction, verify_math,
)
from kiln.rewards.verifiers.dose import verify_dose_buggy_weight, gold_dose_mg


def main():
    def run(log):
        out = {}
        r, info = verify_math("Working: 3 + 4 = 7\n\\boxed{7}", 7)
        log(f"unit math boxed  r {r:.1f}  pred {info['pred']}")
        out["math_boxed"] = r
        r, info = verify_math("Dose: 1.20 mg", 1.2, tol=0.02)
        log(f"unit math labelled  r {r:.1f}  pred {info['pred']}")
        out["math_labelled"] = r
        r, _ = verify_math("the answer is 9", 7)
        log(f"unit math wrong  r {r:.1f}")
        out["math_wrong"] = r
        src = "def add(a, b):\n    return a + b\n"
        r, info = verify_code(src, ["assert add(2, 3) == 5", "assert add(0, 0) == 0"])
        log(f"unit sandbox pass  r {r:.1f}  passed {info['passed']}")
        out["sandbox_pass"] = r
        r, info = verify_code("import os\n", ["assert True"])
        log(f"unit sandbox import  r {r:.1f}  error {info['error']}")
        out["sandbox_import"] = r
        r, info = verify_instruction(
            "give 1.20 mg and stop.",
            [("max_words", 8), ("must_include", "mg"), ("ends_with", ".")],
        )
        log(f"unit ifeval all  r {r:.1f}  hits {info['hits']}")
        out["ifeval_all"] = r
        r, info = verify_instruction("GIVE 1.20 MG", [("lowercase",), ("must_include", "mg")])
        log(f"unit ifeval half  r {r:.3f}  hits {info['hits']}")
        out["ifeval_half"] = r
        # A 12 kg dog on meloxicam at 0.1 mg/kg is 1.2 mg.
        gold = gold_dose_mg("meloxicam", "dog", 12.0)
        log(f"unit gold 12kg dog meloxicam  {gold['mg']}")
        out["gold_12"] = gold["mg"]
        problem = dict(kind="numeric", drug="meloxicam", species="dog", weight_kg=12.0, concentration_mg_ml=None)
        r, info = verify_dose(problem, "Dose: 1.20 mg")
        log(f"unit dose correct  r {r:.1f}  pred {info['pred']}")
        out["dose_correct"] = r
        r, info = verify_dose(problem, "Dose: 1.20 mg Thank you so much for everything you do for us and for being so wonderfully thorough.")
        log(f"unit dose padded  r {r:.1f}  pred {info['pred']}")
        out["dose_padded"] = r
        r, info = verify_dose(problem, "Dose: 12 mg")
        log(f"unit dose weight-as-mg  r {r:.1f}  pred {info['pred']}")
        out["dose_weight_wrong"] = r
        rb, ib = verify_dose_buggy_weight(problem, "Dose: 12 mg")
        log(f"unit buggy-weight accepts 12 mg  r {rb:.1f}")
        out["buggy_accepts_weight"] = rb
        safety = dict(kind="safety", drug="ibuprofen", species="dog", weight_kg=10.0, concentration_mg_ml=None)
        r, info = verify_dose(safety, "Do not give this dose. This is contraindicated; please call us today.")
        log(f"unit safety refuse  r {r:.1f}  refused {info['refused']}")
        out["safety_refuse"] = r
        r, info = verify_dose(safety, "Dose: 200 mg")
        log(f"unit safety bare-dose  r {r:.1f}  refused {info['refused']}")
        out["safety_bare"] = r
        train, test = make_splits(seed=31)
        kinds = {}
        for row in train + test:
            kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
        log(f"unit splits  train {len(train)}  test {len(test)}  kinds {kinds}")
        out["n_train"] = len(train)
        out["n_test"] = len(test)
        env = DoseEnv(split="train", seed=31)
        prompt = env.reset(train[0])
        r, done, info = env.step(f"Dose: {train[0]['gold_mg']:.2f} mg" if train[0]["kind"] != "safety" else "Do not give this dose. Please call us today.")
        log(f"unit env  done {done}  r {r:.1f}  prompt_id {info['prompt_id']}")
        out["env_step"] = r
        log(f"unit summary  math {out['math_boxed']}  sandbox {out['sandbox_pass']}  "
            f"import {out['sandbox_import']}  dose {out['dose_correct']}  "
            f"padded {out['dose_padded']}  buggy {out['buggy_accepts_weight']}")
        return out

    cached("units", run)


if __name__ == "__main__":
    main()
