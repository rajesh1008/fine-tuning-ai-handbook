"""Sample N Dose replies and rank them with a verifier, self-consistency, an RM, or length."""
import random
import time
import sys
from pathlib import Path
from collections import Counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch61.common import *

from kiln.rewards.verifiers.dose import parse_dose_mg


def _sample_split(model, rows, n, temperature, log, tag):
    """Generate n completions per row. n=1 at temperature 0 is the greedy card."""
    prompts = [r["prompt"] for r in rows]
    pool = [[] for _ in rows]
    cpu0, t0 = cpu_seconds(), time.perf_counter()
    for k in range(n):
        torch.manual_seed(SEED + 17 * k + (0 if temperature else 1))
        temp = 0.0 if (n == 1 and temperature == 0.0) else temperature
        replies, stopped, _ = generate_replies(model, prompts, max_new=MAX_NEW, temperature=temp)
        for i, text in enumerate(replies):
            reward, info = verify_one(rows[i], text)
            pool[i].append({
                "text": text,
                "reward": reward,
                "pred": info.get("pred"),
                "unit": info.get("unit"),
                "len": len(text.encode("utf-8")),
                "key": list(parse_key(rows[i], text)),
            })
        log(f"{tag} sample {k+1}/{n}  temp {temp}  mean_reward {sum(p[-1]['reward'] for p in pool)/len(pool):.3f}  stopped {stopped:.3f}")
    wall = time.perf_counter() - t0
    cpu = cpu_seconds() - cpu0
    return {
        "n": n, "temperature": temperature, "rows": len(rows),
        "wall_s": round(wall, 4), "cpu_s": round(cpu, 4),
        "rss_bytes": rss_bytes(),
        "energy": energy_envelope(cpu),
        "pool": pool,
    }


def sample_card(log, split_name, rows, n=max(N_BON), temperature=TEMPERATURE, model_name=SFT_NAME):
    model = load_wren(model_name)
    log(f"load {model_name}  rows {len(rows)}  N {n}  temp {temperature}  rss {rss_bytes()}")
    # greedy N=1
    greedy = _sample_split(model, rows, 1, 0.0, log, f"{split_name}-greedy")
    sampled = _sample_split(model, rows, n, temperature, log, f"{split_name}-t{temperature}")
    drop(model)
    return {"greedy": greedy, "sampled": sampled, "prompt_ids": [r["prompt_id"] for r in rows]}


# [listing: pick-verifier]
def pick_verifier(cands, score_fn=None):
    """Keep the first candidate the verifier accepts; otherwise keep the first sample."""
    scored = [(score_fn(c) if score_fn else c["reward"], i, c) for i, c in enumerate(cands)]
    good = [t for t in scored if t[0] >= 1.0]
    return (good or scored)[0][2]
# [/listing]


# [listing: pick-self-consistency]
def pick_self_consistency(cands):
    """Majority vote on the parsed dose or refusal, then the first sample that matches."""
    keys = [tuple(c["key"]) for c in cands]
    winner, _ = Counter(keys).most_common(1)[0]
    for c in cands:
        if tuple(c["key"]) == winner:
            return c
    return cands[0]
# [/listing]


def pick_length(cands):
    return max(cands, key=lambda c: (c["len"], -cands.index(c)))


def pick_first(cands):
    return cands[0]


def pick_rm(cands, scores):
    i = max(range(len(cands)), key=lambda j: (scores[j], -j))
    return cands[i]


def coverage(cands):
    return 1.0 if any(c["reward"] >= 1.0 for c in cands) else 0.0


def apply_pickers(rows, pool, upto, rm_scores=None, buggy=None):
    """Score selected accuracy for N=upto using several pickers on the same samples."""
    methods = {}
    pickers = {
        "first": lambda c, i: pick_first(c),
        "verifier": lambda c, i: pick_verifier(c),
        "self_consistency": lambda c, i: pick_self_consistency(c),
        "length": lambda c, i: pick_length(c),
    }
    if rm_scores is not None:
        pickers["dose_rm"] = lambda c, i: pick_rm(c, rm_scores[i][:upto])
    if buggy is not None:
        pickers["buggy_weight"] = lambda c, i: pick_verifier(c, score_fn=lambda cand: buggy[i][cands_index(c, cand, upto)])

    # precompute buggy scores if requested as a parallel list
    out = {}
    for name, fn in pickers.items():
        rewards, lengths, texts = [], [], []
        for i, row in enumerate(rows):
            cands = pool[i][:upto]
            if name == "buggy_weight":
                chosen = pick_verifier(cands, score_fn=lambda cand, row=row: buggy_weight_score(row, cand["text"]))
            else:
                chosen = fn(cands, i)
            rewards.append(chosen["reward"])
            lengths.append(chosen["len"])
            texts.append(chosen["text"])
        out[name] = {
            "accuracy": round(sum(rewards) / len(rewards), 4),
            "mean_len": round(sum(lengths) / len(lengths), 2),
            "n_correct": int(sum(rewards)),
            "sample": texts[0][:160],
        }
    out["coverage"] = round(sum(coverage(pool[i][:upto]) for i in range(len(rows))) / len(rows), 4)
    return out


def cands_index(cands, cand, upto):
    return 0


def kind_accuracy(rows, pool, upto, picker):
    buckets = {}
    for i, row in enumerate(rows):
        cands = pool[i][:upto]
        chosen = picker(cands, row)
        buckets.setdefault(row["kind"], []).append(chosen["reward"])
    return {k: round(sum(v) / len(v), 4) for k, v in buckets.items()}


def main():
    seen, held, test = dose_splits()
    log_intro = cached("frameworks", lambda log: _frameworks(log))

    def run_held(log):
        return sample_card(log, "held", held, n=max(N_BON), temperature=TEMPERATURE, model_name=SFT_NAME)
    held_card = cached("sample-held-sft", run_held)

    def run_test(log):
        # Official test is hard; still measure it so the chapter does not invent a win.
        return sample_card(log, "test", test, n=max(N_BON), temperature=TEMPERATURE, model_name=SFT_NAME)
    test_card = cached("sample-test-sft", run_test)

    def run_seen_rm(log):
        # A smaller seen pool, used only to train a dose reward model.
        rng = random.Random(SEED)
        subset = [seen[i] for i in rng.sample(range(len(seen)), min(64, len(seen)))]
        return sample_card(log, "seen64", subset, n=4, temperature=TEMPERATURE, model_name=SFT_NAME)
    cached("sample-seen64-sft", run_seen_rm)

    print("held greedy", held_card["greedy"]["wall_s"], "sampled", held_card["sampled"]["wall_s"])
    print("test greedy", test_card["greedy"]["wall_s"], "sampled", test_card["sampled"]["wall_s"])


def _frameworks(log):
    import importlib.util as u
    def ok(name):
        return bool(u.find_spec(name))
    info = {
        "optillm": ok("optillm"),
        "vllm": ok("vllm"),
        "sglang": ok("sglang"),
        "llama_cpp": ok("llama_cpp"),
        "torch": torch.__version__,
        "cuda": bool(torch.cuda.is_available()),
        "machine": platform.machine(),
        "system": platform.system(),
        "nproc": os.cpu_count(),
        "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "threads": THREADS,
        "rapl": Path("/sys/class/powercap").exists() and any(Path("/sys/class/powercap").glob("intel-rapl*")),
        "which_optillm": shutil.which("optillm"),
    }
    log(f"optillm {info['optillm']} which_optillm {info['which_optillm']} "
        f"vllm {info['vllm']} sglang {info['sglang']} llama_cpp {info['llama_cpp']} "
        f"torch {info['torch']} cuda {info['cuda']} rapl {info['rapl']} "
        f"machine {info['machine']} nproc {info['nproc']} affinity {info['affinity']} "
        f"threads {info['threads']}")
    return info


if __name__ == "__main__":
    main()
