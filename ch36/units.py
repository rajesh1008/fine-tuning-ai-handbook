"""Unit checks for the cost model, A-3PO alpha, inverted IS, and the simulator."""
import torch

from async_rollout_sim import SimConfig, simulate
from kiln.rl.cost_model import (
    GPU_HOUR_USD, cost_row, invert_behavior_lp, prox_alpha, prox_logp,
)


def main():
    print("== units ==")
    a0, a1, a4 = prox_alpha(0), prox_alpha(1), prox_alpha(4)
    print(f"unit alpha  d0 {a0:.3f}  d1 {a1:.3f}  d4 {a4:.3f}")
    beh = torch.tensor([-1.0, -2.0])
    tgt = torch.tensor([-0.5, -0.5])
    mid = prox_logp(beh, tgt, 2)
    print(f"unit prox  d2 {mid.tolist()}")

    train_lp = torch.tensor([[0.0, -1.0]], requires_grad=True)
    roll_lp = torch.tensor([[-1.0, 0.0]])
    inv = invert_behavior_lp(train_lp, roll_lp)
    ratio = (train_lp - inv).exp()
    official = (train_lp - roll_lp).exp()
    print(f"unit is  official {official.detach().tolist()}  inverted {ratio.detach().tolist()}  "
          f"grad_ok {train_lp.requires_grad}")

    row = cost_row(1000, rollout_tokens=64 * 160, train_tokens=64 * 160,
                   n_rollout=6, n_train=2, overlap=False, hosted_usd=0.25)
    row_a = cost_row(1000, rollout_tokens=64 * 160, train_tokens=64 * 160,
                     n_rollout=6, n_train=2, overlap=True, hosted_usd=0.25)
    print(f"unit cost  sync_usd {row['usd']:.4f}  async_usd {row_a['usd']:.4f}  "
          f"sync_wall {row['wall_hours']:.6f}  async_wall {row_a['wall_hours']:.6f}  "
          f"price {GPU_HOUR_USD}")

    colo = simulate(SimConfig(name="u_colo", mode="colocated", n_steps=8, seed=36))
    dis = simulate(SimConfig(name="u_dis", mode="disagg_sync", n_steps=8, seed=36))
    async2 = simulate(SimConfig(name="u_as", mode="async", n_steps=8, max_staleness=2, seed=36))
    print(f"unit sim  colo_util {colo['util']:.3f}  dis_util {dis['util']:.3f}  "
          f"async_util {async2['util']:.3f}  async_mean_stale {async2['mean_staleness']:.3f}  "
          f"async_trained {async2['n_trained']}")
    ok = (
        a0 == 1.0 and a1 == 1.0 and abs(a4 - 0.25) < 1e-12
        and row["usd"] > row_a["usd"]
        and async2["n_trained"] == 8
        and colo["mean_staleness"] == 0.0
        and official[0, 0] > 1.0
        and ratio[0, 0] < 1.0
    )
    print(f"unit summary  ok {ok}")
    if not ok:
        raise SystemExit("ch36 units failed")


if __name__ == "__main__":
    main()
