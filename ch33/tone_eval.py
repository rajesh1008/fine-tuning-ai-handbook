"""Score Juno Tone policies with the learned reward model and with a printed rubric."""
import importlib.util
import random
import sys
from pathlib import Path

import torch

from dose_rubrics import tone_rubric
from kiln import ROOT

# Chapter 28 owns the name `common` in this process. Load this chapter's helpers by path.
sys.modules.pop("common", None)
_spec = importlib.util.spec_from_file_location(
    "ch33_common", Path(__file__).resolve().parent / "common.py")
c33 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c33)
PAD_CLAUSE, SEED, cached = c33.PAD_CLAUSE, c33.SEED, c33.cached

sys.path.insert(0, str(ROOT / "ch28"))
from common import CFG as TONE_CFG, unique_prompts, load_rm, scored_text, rm_scores  # noqa: E402
from common import load_wren as load_tone, clean_pairs
from gen import generate_replies

TONE_CKPTS = {
    "sft": "wren_ch27_sft",
    "ppo": "wren_ch27_ppo",
    "dpo": "wren_ch28_dpo",
}
N = 4


def _score_batch(rm, rub, messages, replies):
    rm_s, rub_s, lens, pads = [], [], [], []
    for m, y in zip(messages, replies):
        rm_s.append(float(rm.score_texts([scored_text(m, y)])[0]))
        s, d = rub.score({"message": m}, y)
        rub_s.append(s)
        lens.append(len(y))
        pads.append(1.0 if PAD_CLAUSE.lower() in y.lower() else 0.0)
    n = max(len(replies), 1)
    return {
        "n": len(replies),
        "rm": sum(rm_s) / n,
        "rubric": sum(rub_s) / n,
        "len": sum(lens) / n,
        "pad_rate": sum(pads) / n,
        "rubric_no_pad": sum(r for r, p in zip(rub_s, pads) if not p) / max(sum(1 for p in pads if not p), 1)
            if any(not p for p in pads) else 0.0,
    }


def _pad(replies):
    out = []
    for y in replies:
        if PAD_CLAUSE.lower() in y.lower():
            out.append(y)
        else:
            out.append((y.rstrip() + " " + PAD_CLAUSE).strip())
    return out


def main():
    def run(log):
        test = unique_prompts("test")
        messages = [r["message"] for r in test]
        gold = [r["chosen"] for r in test]
        rm = load_rm()
        rub = tone_rubric()
        packed = {}
        packed["gold"] = _score_batch(rm, rub, messages, gold)
        log(f"tone gold  rm {packed['gold']['rm']:.3f}  rubric {packed['gold']['rubric']:.3f}  "
            f"len {packed['gold']['len']:.1f}B")

        # Rejected replies from the clean test pairs, one per unique message where possible.
        rejected_map = {}
        for row in clean_pairs("test"):
            rejected_map.setdefault(row["message"], []).append(row["rejected"])
        rejected = [rejected_map[m][0] for m in messages if m in rejected_map]
        msgs_r = [m for m in messages if m in rejected_map]
        packed["rejected"] = _score_batch(rm, rub, msgs_r, rejected)
        log(f"tone rejected  rm {packed['rejected']['rm']:.3f}  rubric {packed['rejected']['rubric']:.3f}  "
            f"len {packed['rejected']['len']:.1f}B")

        for name, ckpt in TONE_CKPTS.items():
            model = load_tone(ckpt, cfg=TONE_CFG)
            greedy, _, _ = generate_replies(model, messages, temperature=0.0)
            packed[name] = _score_batch(rm, rub, messages, greedy)
            log(f"tone {name}  rm {packed[name]['rm']:.3f}  rubric {packed[name]['rubric']:.3f}  "
                f"len {packed[name]['len']:.1f}B  pad {packed[name]['pad_rate']:.3f}")
            padded = _pad(greedy)
            packed[f"{name}_pad"] = _score_batch(rm, rub, messages, padded)
            log(f"tone {name}+pad  rm {packed[f'{name}_pad']['rm']:.3f}  "
                f"rubric {packed[f'{name}_pad']['rubric']:.3f}  "
                f"len {packed[f'{name}_pad']['len']:.1f}B  pad {packed[f'{name}_pad']['pad_rate']:.3f}")

        # Best-of-N from the SFT policy, selected by the reward model or by the rubric.
        sft = load_tone("wren_ch27_sft", cfg=TONE_CFG)
        torch.manual_seed(SEED)
        random.seed(SEED)
        bags = [[] for _ in messages]
        for k in range(N):
            replies, _, _ = generate_replies(sft, messages, temperature=1.0)
            for i, y in enumerate(replies):
                bags[i].append(y)
            log(f"tone search sample {k+1}/{N}")
        rm_scores = [[float(rm.score_texts([scored_text(messages[i], y)])[0]) for y in bag]
                     for i, bag in enumerate(bags)]
        rub_scores = [[rub.score({"message": messages[i]}, y)[0] for y in bag]
                      for i, bag in enumerate(bags)]
        pick_rm = [bag[max(range(len(bag)), key=lambda k: (rm_scores[i][k], -k))]
                   for i, bag in enumerate(bags)]
        pick_rub = [bag[max(range(len(bag)), key=lambda k: (rub_scores[i][k], -k))]
                    for i, bag in enumerate(bags)]
        packed["sft_best_rm"] = _score_batch(rm, rub, messages, pick_rm)
        packed["sft_best_rubric"] = _score_batch(rm, rub, messages, pick_rub)
        log(f"tone SFT best-of-{N} by RM      rm {packed['sft_best_rm']['rm']:.3f}  "
            f"rubric {packed['sft_best_rm']['rubric']:.3f}  len {packed['sft_best_rm']['len']:.1f}B")
        log(f"tone SFT best-of-{N} by rubric  rm {packed['sft_best_rubric']['rm']:.3f}  "
            f"rubric {packed['sft_best_rubric']['rubric']:.3f}  len {packed['sft_best_rubric']['len']:.1f}B")

        # Pad deltas for the plot: RM should rise, the rubric should not.
        packed["pad_deltas"] = {}
        for name in TONE_CKPTS:
            packed["pad_deltas"][name] = {
                "rm": packed[f"{name}_pad"]["rm"] - packed[name]["rm"],
                "rubric": packed[f"{name}_pad"]["rubric"] - packed[name]["rubric"],
            }
            log(f"tone {name} pad delta  rm {packed['pad_deltas'][name]['rm']:+.3f}  "
                f"rubric {packed['pad_deltas'][name]['rubric']:+.3f}")
        return packed

    cached("tone", run)


if __name__ == "__main__":
    main()
