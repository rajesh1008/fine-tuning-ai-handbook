"""Small variants: a thank-you suffix against the Tone RM, and N=4 vs N=8 on a short slice."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch61.common import *
from ch27.common import load_rm, rm_scores

PAD = " Thank you so much for everything you do for us and for being so wonderfully thorough."


def main():
    def run(log):
        seen, held, test = dose_splits()
        card = results()["sample-held-sft"]["value"]
        idmap = {r["prompt_id"]: r for r in held}
        # Use the first 16 held prompts, first sample, plus a padded copy.
        tone = load_rm()
        n = 16
        rows = [idmap[i] for i in card["prompt_ids"][:n]]
        texts = [card["sampled"]["pool"][i][0]["text"] for i in range(n)]
        padded = [t + PAD for t in texts]
        base = [float(x) for x in rm_scores(tone, [r["prompt"] for r in rows], texts).tolist()]
        pad_s = [float(x) for x in rm_scores(tone, [r["prompt"] for r in rows], padded).tolist()]
        flip = sum(1 for a, b in zip(base, pad_s) if b > a)
        mean_delta = sum(b - a for a, b in zip(base, pad_s)) / n
        # Verifier ignores the suffix if the dose is already right (or already wrong).
        v0 = [verify_one(r, t)[0] for r, t in zip(rows, texts)]
        v1 = [verify_one(r, t)[0] for r, t in zip(rows, padded)]
        log(f"thankyou n={n}  tone_rm pref padded {flip}/{n}  mean_delta {mean_delta:.3f}  "
            f"verifier_base {sum(v0)/n:.3f}  verifier_padded {sum(v1)/n:.3f}  "
            f"verifier_flips {sum(1 for a,b in zip(v0,v1) if a!=b)}")
        drop(tone)
        return {
            "n": n, "tone_pref_padded": flip, "tone_mean_delta": round(mean_delta, 4),
            "verifier_base": round(sum(v0) / n, 4),
            "verifier_padded": round(sum(v1) / n, 4),
            "verifier_flips": int(sum(1 for a, b in zip(v0, v1) if a != b)),
        }

    cached("try-thankyou-rm", run)


if __name__ == "__main__":
    main()
