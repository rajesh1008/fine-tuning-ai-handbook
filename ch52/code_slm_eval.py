"""Train a tiny code model, grade it by execution, then fine-tune with feedback."""
from __future__ import annotations

import math
from pathlib import Path

import torch

from common import (
    ART, K_GRID, N_SAMPLE, N_STEPS_EXEC, N_STEPS_INJECT, N_STEPS_SFT, SEED,
    Vocab, cached, generate, load_model, make_model, nll_on, save_model,
    seed_all, train_sft,
)
from kiln.eval.stats import pass_at_k_mean
from tasks import ALPHABET, HELD, TRAIN, execute, full_program, syntax_ok


def build_vocab():
    chars = ALPHABET
    for t in TRAIN + HELD:
        for ch in t["prompt"] + t["gold"]:
            if ch not in chars:
                chars += ch
    return Vocab(chars)


def gold_texts(tasks):
    return [t["prompt"] + t["gold"] for t in tasks]


def sample_completion(model, vocab, task, greedy=False, gen=None, temperature=0.8):
    return generate(
        model, vocab, task["prompt"], max_new=40,
        temperature=0.0 if greedy else temperature,
        greedy=greedy, gen=gen,
    )


def grade_task(model, vocab, task, n=N_SAMPLE, seed=SEED, tests="hidden"):
    cases = task[tests]
    gen = torch.Generator().manual_seed(seed + 17 * (hash(task["name"]) % 10007))
    bits = []
    syn = []
    greedy = sample_completion(model, vocab, task, greedy=True)
    program = full_program(task, greedy)
    greedy_ok = execute(program, cases)
    greedy_syn = syntax_ok(program)
    for i in range(n):
        g = torch.Generator().manual_seed(int(gen.initial_seed()) + i + 1)
        comp = sample_completion(model, vocab, task, greedy=False, gen=g)
        prog = full_program(task, comp)
        bits.append(int(execute(prog, cases)))
        syn.append(int(syntax_ok(prog)))
    return dict(
        name=task["name"],
        n_correct=int(sum(bits)),
        n=n,
        syntax=round(sum(syn) / n, 3),
        greedy_ok=int(greedy_ok),
        greedy_syntax=int(greedy_syn),
        greedy=greedy.replace("\n", "\\n"),
    )


def grade_set(model, vocab, tasks, tag, tests="hidden", log=None, seed=SEED):
    rows = [grade_task(model, vocab, t, seed=seed) if tests == "hidden"
            else grade_task(model, vocab, t, tests=tests, seed=seed)
            for t in tasks]
    counts = [r["n_correct"] for r in rows]
    pack = {f"pass@{k}": round(pass_at_k_mean(counts, N_SAMPLE, k), 4) for k in K_GRID}
    pack["syntax"] = round(sum(r["syntax"] for r in rows) / len(rows), 4)
    pack["greedy"] = round(sum(r["greedy_ok"] for r in rows) / len(rows), 4)
    pack["n_tasks"] = len(tasks)
    pack["n_sample"] = N_SAMPLE
    pack["tests"] = tests
    pack["rows"] = rows
    if log:
        bits = "  ".join(f"pass@{k}={pack[f'pass@{k}']}" for k in K_GRID)
        log(f"grade_{tag}  {bits}  syntax {pack['syntax']}  greedy {pack['greedy']}  n {len(tasks)}")
        for r in rows:
            log(f"  {r['name']:8s}  correct {r['n_correct']}/{r['n']}  syntax {r['syntax']}  greedy {r['greedy_ok']}  {r['greedy'][:40]}")
    return pack


def train_feedback(model, vocab, tasks, steps, kind, lr=1e-3, group=4, seed=SEED, log=None, tag="exec"):
    """kind='execute' keeps public-test winners plus gold; kind='syntax' keeps parse-ok samples, no gold."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed + 99)
    t0 = __import__("time").perf_counter()
    best_r, last_r = 0.0, 0.0
    gold = {t["name"]: t["prompt"] + t["gold"] for t in tasks}
    fails = []
    temp = 0.6 if kind == "execute" else 0.9
    for step in range(1, steps + 1):
        if kind == "execute" and (step % 5 == 1 or not fails):
            fails = []
            for t in tasks:
                comp = sample_completion(model, vocab, t, greedy=True)
                if not execute(full_program(t, comp), t["public"]):
                    fails.append(t)
        if kind == "execute" and fails and int(torch.randint(0, 4, (1,), generator=g)) > 0:
            task = fails[int(torch.randint(0, len(fails), (1,), generator=g))]
        else:
            task = tasks[int(torch.randint(0, len(tasks), (1,), generator=g))]
        winners = [gold[task["name"]]] if kind == "execute" else []
        n_ok = 0
        for j in range(group):
            gj = torch.Generator().manual_seed(seed + step * 17 + j)
            comp = sample_completion(model, vocab, task, greedy=False, gen=gj, temperature=temp)
            prog = full_program(task, comp)
            ok = execute(prog, task["public"]) if kind == "execute" else syntax_ok(prog)
            if ok:
                n_ok += 1
                winners.append(task["prompt"] + comp)
        last_r = n_ok / group
        if last_r > best_r:
            best_r = last_r
        if not winners:
            continue
        loss = nll_on(model, vocab, winners)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if log and (step == 1 or step == steps or step % 25 == 0):
            wall = __import__("time").perf_counter() - t0
            fail_names = ",".join(t["name"] for t in fails) if kind == "execute" else "-"
            log(f"{tag} step {step:4d}  task {task['name']}  reward {last_r:.4f}  best {best_r:.4f}  "
                f"loss {float(loss):.4f}  fails {fail_names}  ({wall:.0f}s)")
    wall = round(__import__("time").perf_counter() - t0, 1)
    return dict(best_reward=round(best_r, 4), last_reward=round(last_r, 4), steps=steps, wall_s=wall, kind=kind, group=group)


def main():
    vocab = build_vocab()

    def recipe(log):
        m0 = make_model(vocab, seed=SEED)
        log(f"recipe seed {SEED}  params {m0.n_params()}  d {m0.tok.embedding_dim}  "
            f"n_layer {m0.enc.num_layers}  ctx {m0.ctx}  vocab {len(vocab)}  "
            f"n_train {len(TRAIN)}  n_held {len(HELD)}  n_sample {N_SAMPLE}")
        return dict(params=m0.n_params(), vocab=len(vocab), n_train=len(TRAIN), n_held=len(HELD))

    rec = cached("recipe", recipe)

    def sft(log):
        model = make_model(vocab, seed=SEED)
        texts = gold_texts(TRAIN)
        stats = train_sft(model, vocab, texts, N_STEPS_SFT, seed=SEED, log=log, tag="sft")
        path = ART / "sft.pt"
        save_model(model, path)
        log(f"sft saved {path}  best_loss {stats['best_loss']}  last_loss {stats['last_loss']}  "
            f"steps {stats['steps']}  wall_s {stats['wall_s']}  params {model.n_params()}")
        model.eval()
        hidden_tr = grade_set(model, vocab, TRAIN, "sft_train", tests="hidden", log=log)
        public_tr = grade_set(model, vocab, TRAIN, "sft_train_public", tests="public", log=log)
        hidden_h = grade_set(model, vocab, HELD, "sft_held", tests="hidden", log=log)
        stats.update(train_hidden=hidden_tr, train_public=public_tr, held_hidden=hidden_h, path=str(path))
        # drop bulky row logs from the cached value? keep them, useful for figures
        return stats

    sft_stats = cached("sft", sft)

    def exec_ft(log):
        model = load_model(vocab, ART / "sft.pt", seed=SEED)
        model.train()
        stats = train_feedback(model, vocab, TRAIN, N_STEPS_EXEC, kind="execute",
                               seed=SEED + 1, log=log, tag="exec")
        path = ART / "exec.pt"
        save_model(model, path)
        log(f"exec saved {path}  best_reward {stats['best_reward']}  last_reward {stats['last_reward']}  "
            f"steps {stats['steps']}  wall_s {stats['wall_s']}  kind execute")
        model.eval()
        hidden_tr = grade_set(model, vocab, TRAIN, "exec_train", tests="hidden", log=log)
        public_tr = grade_set(model, vocab, TRAIN, "exec_train_public", tests="public", log=log)
        hidden_h = grade_set(model, vocab, HELD, "exec_held", tests="hidden", log=log)
        stats.update(train_hidden=hidden_tr, train_public=public_tr, held_hidden=hidden_h, path=str(path))
        return stats

    exec_stats = cached("exec", exec_ft)

    def inject(log):
        model = load_model(vocab, ART / "sft.pt", seed=SEED)
        model.train()
        stats = train_feedback(model, vocab, TRAIN, N_STEPS_INJECT, kind="syntax",
                               lr=3e-3, seed=SEED + 2, log=log, tag="inject")
        path = ART / "inject.pt"
        save_model(model, path)
        log(f"inject saved {path}  best_reward {stats['best_reward']}  last_reward {stats['last_reward']}  "
            f"steps {stats['steps']}  wall_s {stats['wall_s']}  kind syntax")
        model.eval()
        hidden_tr = grade_set(model, vocab, TRAIN, "inject_train", tests="hidden", log=log)
        public_tr = grade_set(model, vocab, TRAIN, "inject_train_public", tests="public", log=log)
        hidden_h = grade_set(model, vocab, HELD, "inject_held", tests="hidden", log=log)
        syn_only = hidden_tr["syntax"]
        log(f"inject_gap  syntax {syn_only}  hidden_pass@1 {hidden_tr['pass@1']}  "
            f"public_pass@1 {public_tr['pass@1']}")
        stats.update(train_hidden=hidden_tr, train_public=public_tr, held_hidden=hidden_h, path=str(path))
        return stats

    cached("inject", inject)
    print("code lab complete")


if __name__ == "__main__":
    main()
