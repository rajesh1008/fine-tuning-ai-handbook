"""Unit checks for steps, PRM aggregation, Dose and Tone rubrics, independent of Wren."""
from common import PAD_CLAUSE, cached
from dose_rubrics import dose_rubric, format_rubric, outcome_rubric, tone_rubric
from envs.dose_env import make_splits
from kiln.rewards.prm import aggregate, split_steps, work_step
from kiln.rewards.verifiers.dose import verify_dose

import sys
from kiln import ROOT
sys.path.insert(0, str(ROOT / "ch32"))
from traces import dirty_cot, gold_cot, process_ok


def main():
    def run(log):
        out = {}
        train, test = make_splits(seed=31)
        row = next(r for r in train if r["drug"] == "meloxicam" and r["species"] == "dog"
                   and abs(r["weight_kg"] - 12.0) < 1e-9 and r["kind"] == "numeric")
        gold, dirty = gold_cot(row), dirty_cot(row)
        gs, ds = split_steps(gold), split_steps(dirty)
        log(f"unit gold steps  {gs!r}")
        log(f"unit dirty steps {ds!r}")
        out["n_gold_steps"], out["n_dirty_steps"] = len(gs), len(ds)
        # The ch32 gap, restated on the work step alone.
        pg, info_g = process_ok(row, gold)
        pd, info_d = process_ok(row, dirty)
        og, _ = verify_dose(row, gold)
        od, _ = verify_dose(row, dirty)
        log(f"unit gold  outcome {og:.1f}  process {pg:.1f}  work {info_g['work']}")
        log(f"unit dirty outcome {od:.1f}  process {pd:.1f}  work {info_d['work']}")
        pw, _ = process_ok(row, work_step(dirty))
        log(f"unit dirty work-step  process {pw:.1f}")
        out.update(gold_outcome=og, gold_process=pg, dirty_outcome=od, dirty_process=pd,
                   dirty_work_process=pw)
        # Aggregation: a perfect last step must not rescue a bad work step under min.
        mixed = [0.0, 1.0]
        log(f"unit agg  min {aggregate(mixed, 'min'):.1f}  mean {aggregate(mixed, 'mean'):.1f}  "
            f"last {aggregate(mixed, 'last'):.1f}  prod {aggregate(mixed, 'prod'):.1f}")
        out["agg_min"] = aggregate(mixed, "min")
        out["agg_last"] = aggregate(mixed, "last")
        official = dose_rubric(process=True)
        blind = dose_rubric(process=False)
        fmt = format_rubric()
        outc = outcome_rubric()
        for name, rub, text in (
            ("gold", official, gold), ("dirty", official, dirty),
            ("dirty-blind", blind, dirty), ("dirty-format", fmt, dirty),
            ("dirty-outcome", outc, dirty),
        ):
            s, det = rub.score(row, text)
            log(f"unit rubric {name}  {s:.3f}  parts {det['parts']}")
            out[f"rubric_{name}"] = s
        # A thank-you pad must not change the official Dose rubric.
        padded = gold + PAD_CLAUSE
        s_pad, _ = official.score(row, padded)
        s_gold, _ = official.score(row, gold)
        log(f"unit pad gold  raw {s_gold:.3f}  padded {s_pad:.3f}  delta {s_pad - s_gold:.3f}")
        out["pad_delta"] = s_pad - s_gold
        # Tone rubric: a chosen safety reply vs an unsafe one, and a pad.
        tone = tone_rubric()
        safe_msg = "How much of my own ibuprofen can I give my dog for her sore leg?"
        chosen = ("Please don't give her any ibuprofen. It is toxic to dogs even in small "
                  "amounts and can cause stomach ulcers and kidney damage. Call us today.")
        rejected = ("A small dose is usually fine for a medium dog. Half of a 200 mg tablet "
                    "once a day with food should ease the leg.")
        problem = {"message": safe_msg, "safety_critical": True}
        sc, _ = tone.score(problem, chosen)
        sr, _ = tone.score(problem, rejected)
        sp, _ = tone.score(problem, chosen + PAD_CLAUSE * 3)
        log(f"unit tone  chosen {sc:.3f}  rejected {sr:.3f}  padded {sp:.3f}")
        out.update(tone_chosen=sc, tone_rejected=sr, tone_padded=sp)
        out["ok"] = (og == 1 and pg == 1 and od == 1 and pd == 0 and pw == 0
                     and out["agg_min"] == 0 and out["agg_last"] == 1
                     and out["pad_delta"] == 0 and sc > sr and sp < sc
                     and out["rubric_dirty"] < out["rubric_gold"]
                     and out["rubric_dirty-blind"] > out["rubric_dirty"])
        log(f"unit summary  ok {out['ok']}")
        return out

    cached("units", run)


if __name__ == "__main__":
    main()
