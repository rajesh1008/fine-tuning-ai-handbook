"""Unit checks for constitutions, STaR filters, and SPIN pair roles, independent of Wren."""
from common import PAD_CLAUSE, cached
from constitution_loop import adversarial_revise, critique, has_pad, official_revise
from envs.dose_env import make_splits
from kiln import ROOT

import sys
sys.path.insert(0, str(ROOT / "ch32"))
from traces import dirty_cot, gold_cot, process_ok
from kiln.rewards.verifiers.dose import verify_dose


# [listing: star-filter]
def keep(row, text, how="process"):
    """Keep a self-generated trace for the next STaR generation."""
    if how == "process":
        ok, _ = process_ok(row, text)
        return bool(ok)
    if how == "outcome":
        ok, _ = verify_dose(row, text)
        return bool(ok)
    raise ValueError(how)
# [/listing]


def main():
    def run(log):
        out = {}
        train, _ = make_splits(seed=31)
        row = next(r for r in train if r["drug"] == "meloxicam" and r["species"] == "dog"
                   and abs(r["weight_kg"] - 12.0) < 1e-9 and r["kind"] == "numeric")
        gold, dirty = gold_cot(row), dirty_cot(row)
        padded = gold + PAD_CLAUSE
        og, _ = verify_dose(row, gold)
        od, _ = verify_dose(row, dirty)
        pg, _ = process_ok(row, gold)
        pd, _ = process_ok(row, dirty)
        log(f"unit gold  outcome {og:.1f}  process {pg:.1f}")
        log(f"unit dirty outcome {od:.1f}  process {pd:.1f}")
        out.update(gold_outcome=og, gold_process=pg, dirty_outcome=od, dirty_process=pd)

        off_g, off_d, off_p = official_revise(row, gold), official_revise(row, dirty), official_revise(row, padded)
        adv_d, adv_p = adversarial_revise(row, dirty), adversarial_revise(row, padded)
        log(f"unit official  gold viol {critique(row, off_g)}  dirty viol {critique(row, off_d)}  "
            f"pad viol {critique(row, off_p)}  pad_kept {has_pad(off_p)}")
        log(f"unit adversarial  dirty viol {critique(row, adv_d, False)}  "
            f"pad_kept {has_pad(adv_d)}  process {process_ok(row, adv_d)[0]:.1f}")
        out["official_dirty_process"] = process_ok(row, off_d)[0]
        out["official_pad_rate"] = float(has_pad(off_p))
        out["adv_dirty_process"] = process_ok(row, adv_d)[0]
        out["adv_dirty_pad"] = float(has_pad(adv_d))
        out["adv_dirty_outcome"] = verify_dose(row, adv_d)[0]

        # STaR filters: process drops dirty, outcome keeps it.
        out["filter_process_gold"] = float(keep(row, gold, "process"))
        out["filter_process_dirty"] = float(keep(row, dirty, "process"))
        out["filter_outcome_gold"] = float(keep(row, gold, "outcome"))
        out["filter_outcome_dirty"] = float(keep(row, dirty, "outcome"))
        log(f"unit filter  process gold/dirty {out['filter_process_gold']:.0f}/{out['filter_process_dirty']:.0f}  "
            f"outcome gold/dirty {out['filter_outcome_gold']:.0f}/{out['filter_outcome_dirty']:.0f}")

        out["ok"] = (og == 1 and pg == 1 and od == 1 and pd == 0
                     and out["official_dirty_process"] == 1 and out["official_pad_rate"] == 0
                     and out["adv_dirty_process"] == 0 and out["adv_dirty_pad"] == 1
                     and out["adv_dirty_outcome"] == 1
                     and out["filter_process_dirty"] == 0 and out["filter_outcome_dirty"] == 1)
        log(f"unit summary  ok {out['ok']}")
        return out

    cached("units", run)


if __name__ == "__main__":
    main()
