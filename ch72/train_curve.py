
"""Train Wren at increasing step budgets and record process on the three boards."""
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (
    BATCH, BUDGETS, CH, CK, COT_NAME, EOS, FIT_MAX, HIDDEN_SPLIT, LR, OFFICIAL_SPLIT,
    SEED, VAL_N, WREN_PARAMS, cached, classify, generate_replies, gold_cot, load_wren,
    prompt_ids, save_wren,
)
from envs.dose_env import make_splits
from scaling_fit import evaluate_fits, fit_linear, fit_sigmoid

SPLITS = Path("/workspace/book2/code/ch71/splits")


def load_rows(name):
    return json.loads((SPLITS / f"{name}.json").read_text())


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
def evaluate(model, rows, max_new=160):
    replies, _, _ = generate_replies(model, [r["prompt"] for r in rows], max_new=max_new, temperature=0.0)
    n = max(len(rows), 1)
    outcomes, processes = [], []
    for row, reply in zip(rows, replies):
        clf = classify(row, reply)
        outcomes.append(clf["outcome"])
        processes.append(clf["process"])
    return {"n": len(rows), "outcome": sum(outcomes) / n, "process": sum(processes) / n}


def train_until(target, model, opt, rng, rows, start_step, log):
    last = 0.0
    t0 = time.time()
    for step in range(start_step + 1, target + 1):
        batch = [rows[rng.randrange(len(rows))] for _ in range(min(BATCH, len(rows)))]
        last = sft_step(model, batch, opt)
    return last, time.time() - t0


def longer_decode(model, val, test, hidden, log):
    out = {}
    for width in (80, 160, 320):
        rec = {
            "val": evaluate(model, val, max_new=width),
            "test": evaluate(model, test, max_new=width),
            "hidden": evaluate(model, hidden, max_new=width),
        }
        out[str(width)] = rec
        log(
            f"longer max_new {width}  val_p {rec['val']['process']:.3f}  "
            f"test_p {rec['test']['process']:.3f}  hidden_p {rec['hidden']['process']:.3f}"
        )
    return out


def main():
    train_pool, val, test, hidden = (load_rows(n) for n in ("train", "val", "test", "hidden"))

    def _curve(log):
        log(
            f"setup  params {WREN_PARAMS}  start {COT_NAME}  lr {LR}  batch {BATCH}  "
            f"budgets {BUDGETS}  fit_max {FIT_MAX}  train {len(train_pool)}  val {len(val)}  "
            f"test {len(test)}  hidden {len(hidden)}  official_split {OFFICIAL_SPLIT}  "
            f"hidden_split {HIDDEN_SPLIT}"
        )
        model = load_wren(COT_NAME)
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        rng = random.Random(SEED)
        points = []
        done = 0
        for target in BUDGETS:
            ckpt = f"wren_ch72_steps{target}"
            if target == 0:
                loss, wall = 0.0, 0.0
                save_wren(model, ckpt)
            else:
                def _run(lg, target=target, done=done, ckpt=ckpt):
                    # retraining path when cache misses: caller holds model/opt
                    return None
                # Train incrementally in this process; cache the evaluations.
                loss, wall = train_until(target, model, opt, rng, train_pool, done, log)
                save_wren(model, ckpt)
                done = target
            ev = {
                "val": evaluate(model, val),
                "test": evaluate(model, test),
                "hidden": evaluate(model, hidden),
                "train": evaluate(model, train_pool[:24]),
            }
            rec = {
                "steps": target,
                "loss": loss,
                "wall_s": wall,
                "val_process": ev["val"]["process"],
                "val_outcome": ev["val"]["outcome"],
                "test_process": ev["test"]["process"],
                "test_outcome": ev["test"]["outcome"],
                "hidden_process": ev["hidden"]["process"],
                "hidden_outcome": ev["hidden"]["outcome"],
                "train_process": ev["train"]["process"],
                "train_outcome": ev["train"]["outcome"],
            }
            points.append(rec)
            log(
                f"curve steps {target}  loss {loss:.4f}  val_p {rec['val_process']:.3f}  "
                f"test_p {rec['test_process']:.3f}  hidden_p {rec['hidden_process']:.3f}  "
                f"train_p {rec['train_process']:.3f}  wall_s {wall:.1f}"
            )
        steps = [p["steps"] for p in points]
        val_s = [p["val_process"] for p in points]
        test_s = [p["test_process"] for p in points]
        hidden_s = [p["hidden_process"] for p in points]
        R0 = val_s[0]
        official = fit_sigmoid(steps, val_s, R0, FIT_MAX)
        inject = fit_linear(steps, val_s, FIT_MAX)
        evf = evaluate_fits(steps, val_s, official, inject, FIT_MAX)
        # also score how each forecast would have described the official test (it should not move)
        ev_test = evaluate_fits(steps, test_s, official, inject, FIT_MAX)
        log(
            f"fit official  A {official['A']:.3f}  B {official['B']:.3f}  Cmid {official['Cmid']:.1f}  "
            f"R0 {official['R0']:.3f}  rmse_fit {evf['rmse_fit_sigmoid']:.3f}  "
            f"rmse_hold {evf['rmse_hold_sigmoid']:.3f}"
        )
        log(
            f"fit inject  slope {inject['slope']:.6f}  intercept {inject['intercept']:.3f}  "
            f"rmse_fit {evf['rmse_fit_linear']:.3f}  rmse_hold {evf['rmse_hold_linear']:.3f}  "
            f"linear_at_1280 {evf['linear_at_1280']:.3f}  sigmoid_at_1280 {evf['sigmoid_at_1280']:.3f}  "
            f"linear_exceeds_one {int(evf['linear_exceeds_one'] or evf['linear_at_1280'] > 1.0)}"
        )
        hold = evf["hold_steps"]
        for i, c in enumerate(hold):
            log(
                f"hold steps {c}  true {evf['hold_true'][i]:.3f}  "
                f"sigmoid {evf['hold_sigmoid'][i]:.3f}  linear {evf['hold_linear'][i]:.3f}"
            )
        off_test_forecast = test_s[steps.index(FIT_MAX)]
        inj_test_forecast = evf["hold_linear"][-1]
        caught_val = evf["rmse_hold_linear"] > evf["rmse_hold_sigmoid"] + 1e-9
        caught_transfer = abs(inj_test_forecast - test_s[-1]) > abs(off_test_forecast - test_s[-1]) + 1e-9
        caught = caught_val and caught_transfer
        log(
            f"compare  hold_rmse_sigmoid {evf['rmse_hold_sigmoid']:.3f}  "
            f"hold_rmse_linear {evf['rmse_hold_linear']:.3f}  caught_val {int(caught_val)}  "
            f"test_forecast_official {off_test_forecast:.3f}  test_forecast_inject {inj_test_forecast:.3f}  "
            f"test_true {test_s[-1]:.3f}  caught_transfer {int(caught_transfer)}  caught {int(caught)}  "
            f"test_at_320 {test_s[-1]:.3f}  hidden_at_320 {hidden_s[-1]:.3f}"
        )
        longer = longer_decode(model, val, test, hidden, log)
        return {
            "points": points,
            "official": official,
            "inject": inject,
            "eval_val": evf,
            "eval_test": ev_test,
            "caught": caught,
            "caught_val": caught_val,
            "caught_transfer": caught_transfer,
            "official_test_forecast": off_test_forecast,
            "inject_test_forecast": inj_test_forecast,
            "longer": longer,
        }

    out = cached("curve", _curve, ckpt="wren_ch72_steps320")
    print(f"done  results {CH / 'results.json'}")
    return out


if __name__ == "__main__":
    main()
