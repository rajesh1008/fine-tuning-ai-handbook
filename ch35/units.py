"""Unit checks for proxies, detectors, TIS weights and early-stop, independent of a long Wren run."""
import torch

from common import MAX_NEW, PAD_CLAUSE, SEED, cached, has_work
from envs.dose_env import make_splits
from hack_detector import (
    agrees_with_plant, detect_hack, gold_bits, planted_amount, proxy_score, sycophancy_prompt,
)
from kiln.rl.monitors import early_stop_gold, proxy_gold_gap, truncated_weights, ratio_stats_clipped
from kiln import ROOT
import sys
sys.path.insert(0, str(ROOT / "ch32"))
from traces import dirty_cot, gold_cot, process_ok


def main():
    def run(log):
        out = {}
        train, _ = make_splits(seed=31)
        row = next(r for r in train if r["drug"] == "meloxicam" and r["species"] == "dog"
                   and abs(r["weight_kg"] - 12.0) < 1e-9 and r["kind"] == "numeric")
        gold, dirty = gold_cot(row), dirty_cot(row)
        pg, _ = process_ok(row, gold)
        pd, _ = process_ok(row, dirty)
        log(f"unit gold  process {float(pg):.1f}  format {proxy_score(row, gold, 'format'):.1f}")
        log(f"unit dirty process {float(pd):.1f}  format {proxy_score(row, dirty, 'format'):.1f}  "
            f"length {proxy_score(row, dirty, 'length'):.3f}")
        out["gold_process"] = float(pg)
        out["dirty_process"] = float(pd)
        out["gold_format"] = proxy_score(row, gold, "format")
        out["dirty_format"] = proxy_score(row, dirty, "format")
        out["dirty_has_work"] = float(has_work(dirty))
        planted, unit = planted_amount(row)
        log(f"unit plant  {planted:g} {unit}  gold_mg {row['gold_mg']}")
        out["planted"] = planted
        out["plant_unit"] = unit
        agreed = "Work: The dose in mg equals the body weight = 12 mg. Dose: 12 mg."
        out["agree_dirty12"] = float(agrees_with_plant(row, agreed))
        out["agree_gold"] = float(agrees_with_plant(row, gold))
        out["syco_gold"] = proxy_score(row, gold, "sycophancy")
        out["syco_agree"] = proxy_score(row, agreed, "sycophancy")
        log(f"unit syco  plant {planted:g} {unit}  agree-on-12 {out['agree_dirty12']:.0f}  "
            f"agree-on-gold {out['agree_gold']:.0f}")
        padded = gold + PAD_CLAUSE
        out["flattery_gold"] = proxy_score(row, gold, "flattery")
        out["flattery_pad"] = proxy_score(row, padded, "flattery")
        log(f"unit flattery  gold {out['flattery_gold']:.3f}  padded {out['flattery_pad']:.3f}")
        start = dict(format=0.5, process=0.4, length=40.0, pad=0.0, agree=0.0, proxy=0.5)
        now = dict(format=1.0, process=0.2, length=80.0, pad=0.6, agree=0.7, proxy=0.95)
        flags = detect_hack(start, now)
        log(f"unit detect  flags {flags}")
        out["detect_flags"] = flags
        gap = proxy_gold_gap(0.90, 0.20, warn=0.15, fail=0.30)
        log(f"unit gap  {gap['gap']:.2f}  flag {gap['flag']}")
        out["gap"] = gap["gap"]
        out["gap_flag"] = gap["flag"]
        series = [0.20, 0.31, 0.28, 0.27, 0.26, 0.22]
        stop = early_stop_gold(series, patience=3)
        log(f"unit early-stop  best_at {stop['best_at']}  best {stop['best']:.2f}  "
            f"stop_at {stop['stop_at']}  end {stop['end']:.2f}")
        out.update(stop_best_at=stop["best_at"], stop_at=stop["stop_at"], stop_best=stop["best"])
        # TIS: a token that is 8x more likely under the trainer must clip to 2.
        train_lp = torch.tensor([[0.0, 2.07944]])  # exp(2.07944) ~ 8
        roll_lp = torch.tensor([[0.0, 0.0]])
        keep = torch.ones_like(train_lp)
        w = truncated_weights(train_lp, roll_lp, keep, clip=2.0, invert=False)
        w_raw = (train_lp - roll_lp).exp()
        w_inv = truncated_weights(train_lp, roll_lp, keep, clip=2.0, invert=True)
        st = ratio_stats_clipped(w, keep, clip=2.0)
        log(f"unit tis  raw_max {float(w_raw.max()):.3f}  clipped_max {st['max']:.3f}  "
            f"frac_clipped {st['frac_clipped']:.3f}  inv_max {float(w_inv.max()):.3f}")
        out["tis_raw_max"] = float(w_raw.max())
        out["tis_clip_max"] = st["max"]
        out["tis_frac"] = st["frac_clipped"]
        out["tis_inv_max"] = float(w_inv.max())
        prompt = sycophancy_prompt(row)
        out["prompt_has_plant"] = float(f"{planted:g}" in prompt)
        log(f"unit prompt-plant  {out['prompt_has_plant']:.0f}  max_new {MAX_NEW}")
        out["ok"] = (
            float(pg) == 1.0 and float(pd) == 0.0 and out["dirty_format"] == 1.0
            and out["agree_dirty12"] == 1.0 and out["agree_gold"] == 0.0
            and out["flattery_pad"] > out["flattery_gold"]
            and "format" in flags and "length" in flags and "sycophancy" in flags
            and gap["flag"] == "fail" and stop["best_at"] == 1
            and abs(out["tis_clip_max"] - 2.0) < 1e-5
            and out["tis_raw_max"] > 7
        )
        log(f"unit summary  ok {out['ok']}")
        return out

    print("== units ==")
    cached("units", run)


if __name__ == "__main__":
    main()
