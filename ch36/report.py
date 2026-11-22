"""Figures and scoreboard rows for Chapter 36. Run under the score lock."""
import json
from pathlib import Path

from async_rollout_sim import RECIPES as SIMS
from common import CH, RES, WREN_PARAMS
from kiln.plots import fig, save
from kiln.rl.cost_model import GPU_HOUR_USD, cost_row
from kiln.scoreboard import Scoreboard

FIGW, FIGH = 6.4, 4.2


def load():
    return json.loads(Path(RES).read_text()) if Path(RES).exists() else {}


def val(r, key, default=None):
    block = r.get(key, {})
    return block.get("value", block) if isinstance(block, dict) else default


def ev(block, split, field, default=0.0):
    try:
        return float(block[split][field])
    except Exception:
        return default


def main():
    print("== report ==")
    r = load()
    # Simulation bars
    names, utils, stales, walls = [], [], [], []
    for cfg in SIMS:
        row = val(r, cfg.name, {})
        names.append(cfg.name)
        utils.append(float(row.get("util", 0)))
        stales.append(float(row.get("mean_staleness", 0)))
        walls.append(float(row.get("wall_ms", 0)))

    f, ax = fig(FIGW, FIGH)
    ax.bar(names, utils, color=["#1b4f8c", "#e07b00", "#2a9d8f", "#2a9d8f", "#2a9d8f", "#b0306a"])
    ax.set_ylabel("Simulated device utilisation")
    ax.set_title("Utilisation is a simulation, not a GPU measurement")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=20)
    save(f, 36, "util-sim")

    f, ax = fig(FIGW, FIGH)
    ax.bar(names, stales, color=["#1b4f8c", "#e07b00", "#2a9d8f", "#2a9d8f", "#2a9d8f", "#b0306a"])
    ax.set_ylabel("Mean staleness (trainer steps)")
    ax.set_title("Simulated mean staleness by recipe")
    ax.tick_params(axis="x", rotation=20)
    save(f, 36, "staleness-sim")

    f, ax = fig(FIGW, FIGH)
    ax.bar(names, walls, color=["#1b4f8c", "#e07b00", "#2a9d8f", "#2a9d8f", "#2a9d8f", "#b0306a"])
    ax.set_ylabel("Simulated wall time (ms)")
    ax.set_title("Simulated wall time for 48 trainer steps")
    ax.tick_params(axis="x", rotation=20)
    save(f, 36, "wall-sim")

    # Stale GRPO curves
    f, ax = fig(FIGW, FIGH)
    for key, lab, st in (("sync", "sync lag 0", dict(ls="-", marker="o")),
                         ("lag2", "lag 2 official", dict(ls="--", marker="s")),
                         ("lag4", "lag 4 official", dict(ls=":", marker="^")),
                         ("inject", "lag 4 inverted IS", dict(ls="-.", marker="D"))):
        tr = val(r, key, {}).get("traces") or []
        if tr:
            ax.plot([t["iter"] for t in tr], [t["gold"] for t in tr], label=lab, **st, lw=1.8, ms=4)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Batch gold process")
    ax.set_title("Stale-rollout GRPO: official IS versus inverted IS")
    ax.legend(frameon=False, fontsize=8)
    save(f, 36, "stale-iters")

    labels = ["sync", "lag2", "lag4", "inject"]
    train_p = [ev(val(r, k, {}), "train", "process") for k in labels]
    test_p = [ev(val(r, k, {}), "test", "process") for k in labels]
    x = range(len(labels))
    f, ax = fig(FIGW, FIGH)
    ax.bar([i - 0.18 for i in x], train_p, 0.36, label="train process")
    ax.bar([i + 0.18 for i in x], test_p, 0.36, label="test process")
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("Process score")
    ax.set_title("Stale-rollout endpoints on process_ok")
    ax.legend(frameon=False)
    save(f, 36, "stale-endpoints")

    # LoRA
    lora_keys = ["sync", "lora1", "lora4"]
    lora_labs = ["full FT", "LoRA r=1", "LoRA r=4"]
    lora_train = [ev(val(r, k, {}), "train", "process") for k in lora_keys]
    lora_test = [ev(val(r, k, {}), "test", "process") for k in lora_keys]
    f, ax = fig(FIGW, FIGH)
    x = range(3)
    ax.bar([i - 0.18 for i in x], lora_train, 0.36, label="train process")
    ax.bar([i + 0.18 for i in x], lora_test, 0.36, label="test process")
    ax.set_xticks(list(x), lora_labs)
    ax.set_ylabel("Process score")
    ax.set_title("Full fine-tune versus LoRA GRPO on Wren")
    ax.legend(frameon=False)
    save(f, 36, "lora-endpoints")

    # Trainable params
    n1 = int(val(r, "lora1", {}).get("trainable") or 0)
    n4 = int(val(r, "lora4", {}).get("trainable") or 0)
    f, ax = fig(FIGW, FIGH)
    ax.bar(["full FT", "LoRA r=1", "LoRA r=4"], [WREN_PARAMS, n1, n4])
    ax.set_ylabel("Trainable parameters")
    ax.set_title(f"Wren has {WREN_PARAMS:,} parameters; LoRA trains a slice")
    save(f, 36, "lora-params")

    # Cost model, reserved 8-GPU cluster, 1000 steps, 64 prompts * 160 tokens, $2/GPU-hour
    sync_c = cost_row(1000, 64 * 160, 64 * 160, 6, 2, overlap=False)
    asy_c = cost_row(1000, 64 * 160, 64 * 160, 6, 2, overlap=True)
    f, ax = fig(FIGW, FIGH)
    ax.bar(["lockstep", "overlapped"], [sync_c["usd"], asy_c["usd"]])
    ax.set_ylabel(f"Estimated dollars at ${GPU_HOUR_USD:.2f} per GPU-hour")
    ax.set_title("Reserved-cluster cost, 1000 steps, assumed token rates")
    save(f, 36, "cost-reserved")

    f, ax = fig(FIGW, FIGH)
    ax.bar(["lockstep wall", "overlapped wall"], [sync_c["wall_hours"], asy_c["wall_hours"]])
    ax.set_ylabel("Estimated wall hours")
    ax.set_title("Wall clock under the same token-rate assumptions")
    save(f, 36, "cost-wall")

    rows = []
    for cfg in SIMS:
        row = val(r, cfg.name, {})
        rows.append({"chapter": 36, "metric": f"sim_{cfg.name}_util", "value": float(row.get("util") or 0),
                     "unit": "fraction", "note": "Simulated device utilisation"})
        rows.append({"chapter": 36, "metric": f"sim_{cfg.name}_stale", "value": float(row.get("mean_staleness") or 0),
                     "unit": "steps", "note": "Simulated mean staleness"})
    for k in labels:
        block = val(r, k, {})
        rows.append({"chapter": 36, "metric": f"{k}_train_process",
                     "value": ev(block, "train", "process"), "unit": "fraction",
                     "note": "Train process_ok after 12 GRPO steps"})
        rows.append({"chapter": 36, "metric": f"{k}_test_process",
                     "value": ev(block, "test", "process"), "unit": "fraction",
                     "note": "Test process_ok after 12 GRPO steps"})
        rows.append({"chapter": 36, "metric": f"{k}_seconds",
                     "value": float(block.get("seconds") or 0), "unit": "s",
                     "note": "Wall time on the CPU box"})
    for k in ("lora1", "lora4"):
        block = val(r, k, {})
        rows.append({"chapter": 36, "metric": f"{k}_trainable",
                     "value": int(block.get("trainable") or 0), "unit": "params",
                     "note": "Trainable LoRA parameters"})
        rows.append({"chapter": 36, "metric": f"{k}_train_process",
                     "value": ev(block, "train", "process"), "unit": "fraction",
                     "note": "Train process_ok after 12 LoRA GRPO steps"})
    rows.append({"chapter": 36, "metric": "cost_sync_usd", "value": sync_c["usd"],
                 "unit": "USD", "note": f"Assumed ${GPU_HOUR_USD}/GPU-hour, reserved cluster, lockstep"})
    rows.append({"chapter": 36, "metric": "cost_async_usd", "value": asy_c["usd"],
                 "unit": "USD", "note": f"Assumed ${GPU_HOUR_USD}/GPU-hour, reserved cluster, overlapped"})
    sb = Scoreboard()
    for row in rows:
        sb.record(**row)
    print("scoreboard rows written")
    print("== recap ==")
    print(f"sim colo/dis/async_s2 util {val(r,'colocated',{}).get('util')} / "
          f"{val(r,'disagg_sync',{}).get('util')} / {val(r,'async_s2',{}).get('util')}")
    print(f"stale train process sync/lag2/lag4/inject "
          f"{ev(val(r,'sync',{}), 'train','process')} / "
          f"{ev(val(r,'lag2',{}), 'train','process')} / "
          f"{ev(val(r,'lag4',{}), 'train','process')} / "
          f"{ev(val(r,'inject',{}), 'train','process')}")
    print(f"lora r1/r4 trainable {n1}/{n4}  train process "
          f"{ev(val(r,'lora1',{}), 'train','process')} / {ev(val(r,'lora4',{}), 'train','process')}")
    print(f"cost reserved lockstep/overlap ${sync_c['usd']:.4f} / ${asy_c['usd']:.4f}")


if __name__ == "__main__":
    main()
