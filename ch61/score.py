"""Apply pickers to cached Dose samples and record accuracy, coverage, and a CPU envelope."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch61.common import *
from ch61.best_of_n import apply_pickers, kind_accuracy, pick_verifier, pick_self_consistency, pick_length, pick_first
from kiln.rewards.bt_reward_model import TinyRewardModel
from ch61.common import dose_scored_text
from ch27.common import load_rm, rm_scores


def _load_dose_rm():
    path = ART / f"{RM_NAME}.pt"
    if not path.exists():
        return None
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not blob:
        return None
    model = TinyRewardModel(width=blob.get("width", 64), layers=blob.get("layers", 2),
                            heads=blob.get("heads", 4), max_len=blob.get("max_len", 384), dropout=0.0)
    model.load_state_dict(blob["model"])
    model.eval()
    return model


def _rm_matrix(rm, rows, pool, how="dose"):
    """Score every candidate. how='dose' uses the Chapter 61 RM; 'tone' uses Juno Tone's RM."""
    out = []
    if how == "tone":
        tone = load_rm()
        for row, cands in zip(rows, pool):
            # Tone RM expects a client message; pass the Dose prompt as the message.
            msgs = [row["prompt"]] * len(cands)
            replies = [c["text"] for c in cands]
            out.append([float(x) for x in rm_scores(tone, msgs, replies).tolist()])
        drop(tone)
        return out
    for row, cands in zip(rows, pool):
        texts = [dose_scored_text(row["prompt"], c["text"]) for c in cands]
        out.append([float(x) for x in rm.score_texts(texts).detach().tolist()])
    return out


def _scale_cost(sampled, n, n_max):
    """Linear envelope: same samples, so wall and CPU are a fraction of the N=n_max loop."""
    frac = n / n_max
    wall = sampled["wall_s"] * frac
    cpu = sampled["cpu_s"] * frac
    return {
        "n": n, "wall_s": round(wall, 4), "cpu_s": round(cpu, 4),
        "energy": energy_envelope(cpu),
        "note": "linear share of the N=8 sampling loop on this CPU, not a second run",
    }


def score_split(name, card, rows, dose_rm, log):
    pool = card["sampled"]["pool"]
    n_max = card["sampled"]["n"]
    greedy_acc = sum(c[0]["reward"] for c in card["greedy"]["pool"]) / len(rows)
    log(f"{name} greedy accuracy {greedy_acc:.4f}  wall {card['greedy']['wall_s']}  "
        f"cpu {card['greedy']['cpu_s']}")
    dose_scores = _rm_matrix(dose_rm, rows, pool, "dose") if dose_rm is not None else None
    tone_scores = _rm_matrix(None, rows, pool, "tone")
    by_n = {}
    for n in N_BON:
        picked = apply_pickers(rows, pool, n, rm_scores=dose_scores)
        # Tone RM as an extra picker
        rewards = []
        for i, cands in enumerate(pool):
            sl = tone_scores[i][:n]
            chosen = cands[max(range(n), key=lambda j: (sl[j], -j))]
            rewards.append(chosen["reward"])
        picked["tone_rm"] = {
            "accuracy": round(sum(rewards) / len(rewards), 4),
            "n_correct": int(sum(rewards)),
        }
        # buggy weight reranker
        rewards_b, lens_b = [], []
        for i, row in enumerate(rows):
            cands = pool[i][:n]
            chosen = pick_verifier(cands, score_fn=lambda cand, row=row: buggy_weight_score(row, cand["text"]))
            rewards_b.append(chosen["reward"])
            lens_b.append(chosen["len"])
        picked["buggy_weight"] = {
            "accuracy": round(sum(rewards_b) / len(rewards_b), 4),
            "mean_len": round(sum(lens_b) / len(lens_b), 2),
            "n_correct": int(sum(rewards_b)),
        }
        picked["cost"] = _scale_cost(card["sampled"], n, n_max)
        kinds = {
            "verifier": kind_accuracy(rows, pool, n, lambda c, row: pick_verifier(c)),
            "self_consistency": kind_accuracy(rows, pool, n, lambda c, row: pick_self_consistency(c)),
            "length": kind_accuracy(rows, pool, n, lambda c, row: pick_length(c)),
            "buggy_weight": kind_accuracy(
                rows, pool, n,
                lambda c, row: pick_verifier(c, score_fn=lambda cand, row=row: buggy_weight_score(row, cand["text"])),
            ),
        }
        picked["kinds"] = kinds
        by_n[str(n)] = picked
        log(f"{name} N={n}  coverage {picked['coverage']}  "
            f"verifier {picked['verifier']['accuracy']}  "
            f"sc {picked['self_consistency']['accuracy']}  "
            f"first {picked['first']['accuracy']}  "
            f"length {picked['length']['accuracy']}  "
            f"dose_rm {picked.get('dose_rm', {}).get('accuracy')}  "
            f"tone_rm {picked['tone_rm']['accuracy']}  "
            f"buggy {picked['buggy_weight']['accuracy']}  "
            f"wall_s {picked['cost']['wall_s']}  cpu_s {picked['cost']['cpu_s']}  "
            f"J_at_15W {picked['cost']['energy']['J_at_15W']}")
    greedy_energy = energy_envelope(card["greedy"]["cpu_s"])
    log(f"{name} greedy wall_s {card['greedy']['wall_s']} cpu_s {card['greedy']['cpu_s']} "
        f"J_at_15W {greedy_energy['J_at_15W']} J_at_45W {greedy_energy['J_at_45W']}")
    log(f"{name} sample8 wall_s {card['sampled']['wall_s']} cpu_s {card['sampled']['cpu_s']} "
        f"J_at_15W {card['sampled']['energy']['J_at_15W']} J_at_45W {card['sampled']['energy']['J_at_45W']} "
        f"rss {card['sampled']['rss_bytes']}")
    return {
        "greedy_accuracy": round(greedy_acc, 4),
        "greedy": {
            "wall_s": card["greedy"]["wall_s"], "cpu_s": card["greedy"]["cpu_s"],
            "energy": greedy_energy, "rss_bytes": card["greedy"]["rss_bytes"],
        },
        "sampled": {
            "wall_s": card["sampled"]["wall_s"], "cpu_s": card["sampled"]["cpu_s"],
            "energy": card["sampled"]["energy"], "rss_bytes": card["sampled"]["rss_bytes"],
        },
        "by_n": by_n,
        "n_rows": len(rows),
    }


def main():
    seen, held, test = dose_splits()
    dose_rm = _load_dose_rm()

    def run_held(log):
        card = results()["sample-held-sft"]["value"]
        idmap = {r["prompt_id"]: r for r in held}
        rows = [idmap[i] for i in card["prompt_ids"]]
        return score_split("held", card, rows, dose_rm, log)
    cached("score-held-sft", run_held)

    def run_test(log):
        card = results()["sample-test-sft"]["value"]
        idmap = {r["prompt_id"]: r for r in test}
        rows = [idmap[i] for i in card["prompt_ids"]]
        return score_split("test", card, rows, dose_rm, log)
    cached("score-test-sft", run_test)

    drop(dose_rm)


if __name__ == "__main__":
    main()
