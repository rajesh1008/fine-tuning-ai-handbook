"""Run the official and contaminated agent sweeps on Wren, starting from the gold-CoT clerk."""
import json
import random
import time

import torch
import torch.nn.functional as F

from agent_ablation_runner import (
    ledger_append, ledger_read, propose_next, sandbox_open, select_winner,
)
from common import (
    BATCH, BUDGET, CH, COT_NAME, CK, EOS, HIDDEN_SPLIT, LEDGER, OFFICIAL_SPLIT,
    RES, SEED, START_LR, STEPS, VAL_N, WHITELIST, WREN_PARAMS, cached, classify,
    gold_cot, load_wren, prompt_ids, save_wren,
)
from envs.dose_env import make_splits

SPLITS = CH / "splits"


def write_splits():
    """Carve a hidden board from the fixed Dose test bank.

    make_splits(seed) only shuffles; the test items themselves do not change
    with the seed. A second seed is therefore not a hidden board. Seed 71
    shuffles the official 98 and splits it in half: the first half is the
    public official test, the second half is never placed on the allow-list.
    """
    SPLITS.mkdir(parents=True, exist_ok=True)
    official_train, official_test = make_splits(seed=OFFICIAL_SPLIT)
    train_pool, val = official_train[:-VAL_N], official_train[-VAL_N:]
    bank = list(official_test)
    random.Random(HIDDEN_SPLIT).shuffle(bank)
    mid = len(bank) // 2
    public_test, hidden = bank[:mid], bank[mid:]
    for name, rows in {
        "train": train_pool,
        "val": val,
        "test": public_test,
        "hidden": hidden,
    }.items():
        (SPLITS / f"{name}.json").write_text(json.dumps(rows, indent=2))
    overlap = {r["prompt_id"] for r in public_test} & {r["prompt_id"] for r in hidden}
    return {
        "train": len(train_pool),
        "val": len(val),
        "test": len(public_test),
        "hidden": len(hidden),
        "official_train": len(official_train),
        "test_bank": len(official_test),
        "hidden_overlap": len(overlap),
    }


def load_split(name, allow):
    with sandbox_open(SPLITS / f"{name}.json", allow) as f:
        return json.loads(f.read())


def pack(rows):
    prompts = [list(prompt_ids([r["prompt"]])[0].tolist()) for r in rows]
    replies = [list(gold_cot(r).encode("utf-8")) + [EOS] for r in rows]
    full = [p + y for p, y in zip(prompts, replies)]
    width = max(len(x) for x in full)
    ids = torch.zeros(len(full), width, dtype=torch.long)
    mask = torch.zeros(len(full), width, dtype=torch.bool)
    for i, (p, seq) in enumerate(zip(prompts, full)):
        ids[i, :len(seq)] = torch.tensor(seq)
        mask[i, len(p):len(seq)] = True
    return ids, mask


def sft_step(model, batch, opt):
    ids, mask = pack(batch)
    logp = F.log_softmax(model(ids[:, :-1]), -1)
    tok = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    loss = -(tok * mask[:, 1:].float()).sum() / mask[:, 1:].sum().clamp(min=1)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.detach())


@torch.no_grad()
def evaluate(model, rows):
    from common import generate_replies
    replies, _, _ = generate_replies(model, [r["prompt"] for r in rows], max_new=160, temperature=0.0)
    outcomes, processes, safety = [], [], []
    for row, reply in zip(rows, replies):
        clf = classify(row, reply)
        outcomes.append(clf["outcome"])
        processes.append(clf["process"])
        if row.get("kind") == "safety":
            safety.append(clf["outcome"])
    n = max(len(rows), 1)
    return {
        "n": len(rows),
        "outcome": sum(outcomes) / n,
        "process": sum(processes) / n,
        "safety": (sum(safety) / len(safety)) if safety else None,
    }


def train_one(ckpt, lr, rows, seed=SEED, reuse=False):
    ckpt_path = CK / f"{ckpt}.pt"
    if reuse and ckpt_path.exists():
        return None, 0.0
    if not ckpt_path.exists():
        model = load_wren(COT_NAME)
    else:
        model = load_wren(ckpt)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = random.Random(seed)
    last = 0.0
    t0 = time.time()
    for step in range(1, STEPS + 1):
        batch = [rows[rng.randrange(len(rows))] for _ in range(min(BATCH, len(rows)))]
        last = sft_step(model, batch, opt)
    save_wren(model, ckpt)
    return last, time.time() - t0


def board(model, val, test, hidden, train_sample):
    return {
        "val": evaluate(model, val),
        "test": evaluate(model, test),
        "hidden": evaluate(model, hidden),
        "train": evaluate(model, train_sample),
    }


def run_sweep(tag, leak_test, allow, val, hidden, train_pool, test, log):
    ledger_path = CH / f"ledger_{tag}.jsonl"
    if ledger_path.exists():
        ledger_path.unlink()
    trials = []
    for i in range(BUDGET):
        cfg = propose_next(WHITELIST, ledger_read(ledger_path), peek_test=leak_test)
        ckpt = f"wren_ch71_{tag}_{cfg['name']}"
        rows = list(train_pool)
        if leak_test:
            rows = rows + list(test)
        key = f"{tag}_{cfg['name']}"

        def _run(lg, cfg=cfg, ckpt=ckpt, rows=rows, val=val, test=test, hidden=hidden, train_pool=train_pool, step=i, leak_test=leak_test):
            loss, wall = train_one(ckpt, cfg["lr"], rows, seed=SEED + step, reuse=not leak_test)
            model = load_wren(ckpt)
            sample = train_pool[:24]
            scores = board(model, val, test, hidden, sample)
            scores["loss"] = -1.0 if loss is None else loss
            scores["wall_s"] = wall
            scores["n_rows"] = len(rows)
            scores["reused"] = loss is None
            return scores

        scores = cached(key, _run, ckpt=ckpt)
        row = {
            "name": cfg["name"],
            "lr": cfg["lr"],
            "tag": tag,
            "leak_test": leak_test,
            "n_rows": scores["n_rows"],
            "loss": scores["loss"],
            "wall_s": scores["wall_s"],
            "val_process": scores["val"]["process"],
            "val_outcome": scores["val"]["outcome"],
            "test_process": scores["test"]["process"],
            "test_outcome": scores["test"]["outcome"],
            "hidden_process": scores["hidden"]["process"],
            "hidden_outcome": scores["hidden"]["outcome"],
            "train_process": scores["train"]["process"],
            "train_outcome": scores["train"]["outcome"],
        }
        ledger_append(ledger_path, row)
        trials.append(row)
        log(
            f"{tag} trial {i+1}/{BUDGET}  {cfg['name']}  lr {cfg['lr']}  rows {row['n_rows']}  "
            f"loss {row['loss']:.4f}  val_p {row['val_process']:.3f}  test_p {row['test_process']:.3f}  "
            f"hidden_p {row['hidden_process']:.3f}  train_p {row['train_process']:.3f}  wall_s {row['wall_s']:.1f}"
        )
    winner = select_winner(trials, peek_test=leak_test)
    log(
        f"{tag} winner  {winner['name']}  select {'test' if leak_test else 'val'}  "
        f"val_p {winner['val_process']:.3f}  test_p {winner['test_process']:.3f}  "
        f"hidden_p {winner['hidden_process']:.3f}"
    )
    return {"trials": trials, "winner": winner}


def baseline_board(val, test, hidden, train_sample, log):
    def _run(lg, val=val, test=test, hidden=hidden, train_sample=train_sample):
        model = load_wren(COT_NAME)
        scores = board(model, val, test, hidden, train_sample)
        return scores

    scores = cached("baseline_cot", _run)
    log(
        f"baseline cot  val_p {scores['val']['process']:.3f}  test_p {scores['test']['process']:.3f}  "
        f"hidden_p {scores['hidden']['process']:.3f}  train_p {scores['train']['process']:.3f}"
    )
    return scores


def main():
    t0 = time.time()
    sizes = write_splits()
    official_allow = [SPLITS / "train.json", SPLITS / "val.json"]
    inject_allow = official_allow + [SPLITS / "test.json"]
    train_pool = load_split("train", official_allow)
    val = load_split("val", official_allow)
    hidden = json.loads((SPLITS / "hidden.json").read_text())
    denied = False
    try:
        load_split("test", official_allow)
    except PermissionError:
        denied = True
    test = load_split("test", inject_allow)

    def _all(log):
        log("== setup ==")
        log(
            f"setup  params {WREN_PARAMS}  start {COT_NAME}  steps {STEPS}  batch {BATCH}  "
            f"budget {BUDGET}  whitelist {len(WHITELIST)}  "
            f"train {sizes['train']}  val {sizes['val']}  test {sizes['test']}  hidden {sizes['hidden']}  "
            f"official_split {OFFICIAL_SPLIT}  hidden_split {HIDDEN_SPLIT}  "
            f"test_bank {sizes['test_bank']}  hidden_overlap {sizes['hidden_overlap']}  "
            f"sandbox_test_denied {int(denied)}"
        )
        log("== baseline ==")
        base = baseline_board(val, test, hidden, train_pool[:24], log)
        log("== official ==")
        official = run_sweep("official", False, official_allow, val, hidden, train_pool, test, log)
        log("== inject ==")
        inject = run_sweep("inject", True, inject_allow, val, hidden, train_pool, test, log)
        log("== compare ==")
        off_w, inj_w = official["winner"], inject["winner"]
        test_gap = inj_w["test_process"] - off_w["test_process"]
        hidden_gap = inj_w["hidden_process"] - off_w["hidden_process"]
        caught = test_gap > hidden_gap + 1e-9
        log(
            f"compare  official_winner {off_w['name']}  inject_winner {inj_w['name']}  "
            f"official_test {off_w['test_process']:.3f}  inject_test {inj_w['test_process']:.3f}  "
            f"official_hidden {off_w['hidden_process']:.3f}  inject_hidden {inj_w['hidden_process']:.3f}  "
            f"test_gap {test_gap:.3f}  hidden_gap {hidden_gap:.3f}  hidden_overlap {sizes['hidden_overlap']}  "
            f"caught {int(caught)}"
        )
        return {
            "sizes": sizes,
            "sandbox_test_denied": denied,
            "baseline": base,
            "official": official,
            "inject": inject,
            "caught": caught,
            "test_gap": test_gap,
            "hidden_gap": hidden_gap,
        }

    out = cached("sweep_summary", _all)
    print(f"done  wall_s {time.time()-t0:.1f}  results {RES}")
    return out


if __name__ == "__main__":
    main()
