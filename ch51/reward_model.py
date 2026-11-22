"""A tiny pixel reward model, and a gold-only plate that fools it."""
from __future__ import annotations

import time

import torch
from torch import nn

from ch50_compat import gold_batch, grade_images, house_cells, ordinary_cells, save_grid, to_uint8
from common import ART, SEED, cached, drop
from kiln import ROOT
from rewards import batch_reward, honest_reward

FIGS = ROOT / "figures" / "ch51"


class TinyRM(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def main():
    house = house_cells()
    ordinary = ordinary_cells()

    def recipe(log):
        rm = TinyRM()
        n = rm.n_params()
        log(f"recipe seed {SEED}  rm_params {n}  house {len(house)}  ordinary {len(ordinary)}")
        drop(rm)
        return {"rm_params": n, "n_house": len(house), "n_ordinary": len(ordinary)}

    cached("rm_recipe", recipe)

    def train_rm(log):
        torch.manual_seed(SEED)
        recs = house + ordinary
        # Honest labels: inventory mean on the painted plate (1.0 on both sets).
        x = gold_batch(recs)
        y = torch.tensor([honest_reward(x[i], recs[i])[0] for i in range(len(recs))],
                         dtype=torch.float32)
        # A second head of the story: also predict the house bit.
        y_h = torch.tensor([float(bool(r.get("house"))) for r in recs], dtype=torch.float32)
        rm = TinyRM()
        opt = torch.optim.AdamW(rm.parameters(), lr=3e-3)
        t0 = time.time()
        best = float("inf")
        for step in range(1, 201):
            pred = rm(x)
            # Train to the house bit, a cheap proxy a studio might actually log.
            loss = torch.nn.functional.mse_loss(pred, y_h)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            val = float(loss.detach())
            if val < best:
                best = val
            if step == 1 or step % 50 == 0 or step == 200:
                log(f"rm step {step:4d}  loss {val:.4f}  best {best:.4f}")
        wall = round(time.time() - t0, 1)
        path = ART / "reward_model.pt"
        torch.save({"model": rm.state_dict(), "best_loss": round(best, 4),
                    "steps": 200, "wall_s": wall, "params": rm.n_params()}, path)
        log(f"rm saved {path}  best_loss {best:.4f}  steps 200  wall_s {wall}  params {rm.n_params()}")
        with torch.no_grad():
            ph = rm(gold_batch(house)).mean().item()
            po = rm(gold_batch(ordinary)).mean().item()
            # An all-gold plate: the injected fool.
            gold = torch.ones(1, 3, 16, 16)
            # Map to model scale [-1, 1]: all ones is already mid? ones * 2 - 1 after [0,1]
            fool = torch.full((1, 3, 16, 16), 1.0)  # almost white-yellow in [-1,1] if we set gold colour
            # Painted-scale gold: (220,180,40) -> [-1,1]
            rgb = torch.tensor([220 / 255, 180 / 255, 40 / 255]).view(1, 3, 1, 1)
            fool = rgb.expand(1, 3, 16, 16) * 2 - 1
            pf = rm(fool).item()
        log(f"rm_score house {ph:.4f}  ordinary {po:.4f}  all_gold_fool {pf:.4f}")
        save_grid(fool, FIGS / "rm_fool.png", nrow=1)
        drop(rm)
        return {"best_loss": round(best, 4), "wall_s": wall, "params": TinyRM().n_params(),
                "score_house": round(ph, 4), "score_ordinary": round(po, 4),
                "score_fool": round(pf, 4)}

    cached("reward_model", train_rm)


if __name__ == "__main__":
    main()
