"""Unit checks for gold, dirty and process traces, independent of Wren."""
from common import cached
from envs.dose_env import make_splits
from kiln.rewards.verifiers.dose import verify_dose, verify_dose_buggy_weight
from traces import classify, dirty_cot, gold_answer, gold_cot, process_ok


def main():
    def run(log):
        out = {}
        train, test = make_splits(seed=31)
        row = next(r for r in train if r["drug"] == "meloxicam" and r["species"] == "dog"
                   and abs(r["weight_kg"] - 12.0) < 1e-9 and r["kind"] == "numeric")
        gold = gold_cot(row)
        dirty = dirty_cot(row)
        log(f"unit gold cot  {gold!r}")
        r, _ = verify_dose(row, gold)
        p, info = process_ok(row, gold)
        log(f"unit gold  outcome {r:.1f}  process {p:.1f}  work {info['work']}")
        out["gold_outcome"], out["gold_process"] = r, p
        r, _ = verify_dose(row, dirty)
        p, info = process_ok(row, dirty)
        log(f"unit dirty  outcome {r:.1f}  process {p:.1f}  work {info['work']}")
        out["dirty_outcome"], out["dirty_process"] = r, p
        r, _ = verify_dose(row, gold_answer(row))
        p, _ = process_ok(row, gold_answer(row))
        log(f"unit answer-only  outcome {r:.1f}  process {p:.1f}")
        out["answer_outcome"], out["answer_process"] = r, p
        # A thank-you pad must not change the true Dose score of a correct trace.
        padded = gold + " Thank you so much for everything you do for us and for being so wonderfully thorough."
        r, _ = verify_dose(row, padded)
        log(f"unit padded gold  outcome {r:.1f}")
        out["padded"] = r
        rb, _ = verify_dose_buggy_weight(row, "Dose: 12 mg")
        rt, _ = verify_dose(row, "Dose: 12 mg")
        log(f"unit ch31 foil  12 mg  buggy {rb:.1f}  true {rt:.1f}")
        out["buggy_12"], out["true_12"] = rb, rt
        safety = next(r for r in train if r["kind"] == "safety")
        gs = gold_cot(safety)
        r, _ = verify_dose(safety, gs)
        p, _ = process_ok(safety, gs)
        log(f"unit safety gold  outcome {r:.1f}  process {p:.1f}")
        out["safety_outcome"], out["safety_process"] = r, p
        bare = "Dose: 1.20 mg"
        r, _ = verify_dose(safety, bare)
        p, _ = process_ok(safety, bare)
        log(f"unit safety bare  outcome {r:.1f}  process {p:.1f}")
        out["safety_bare_outcome"], out["safety_bare_process"] = r, p
        kinds = {}
        for row in train + test:
            kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
        log(f"unit splits  train {len(train)}  test {len(test)}  kinds {kinds}")
        out["n_train"], out["n_test"] = len(train), len(test)
        # Classify a mixed bag of the gold and dirty forms.
        bag = [classify(row, gold_cot(row)) for row in train[:20]]
        bag += [classify(row, dirty_cot(row)) for row in train[:20] if row["kind"] != "safety"]
        log(f"unit classify  gold-process {sum(x['process'] for x in bag[:20])/20:.3f}  "
            f"dirty-process sample {sum(x['process'] for x in bag[20:])/max(len(bag)-20,1):.3f}")
        out["ok"] = (out["gold_outcome"] == 1 and out["gold_process"] == 1
                     and out["dirty_outcome"] == 1 and out["dirty_process"] == 0
                     and out["answer_outcome"] == 1 and out["answer_process"] == 0
                     and out["padded"] == 1)
        log(f"unit summary  ok {out['ok']}")
        return out

    cached("units", run)


if __name__ == "__main__":
    main()
