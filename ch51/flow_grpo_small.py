"""Flow-GRPO with and without a KL term, a small DDPO, and a gold-proxy inject."""
from __future__ import annotations

from ch50_compat import grade_images, house_cells, ordinary_cells, load_lora_c50, sample_flow, save_grid
from common import CH50_ART, N_SAMPLE, SEED, cached, drop
from kiln import ROOT
from rewards import batch_reward
from train_align import load_studio, sample_sde, train_ddpo, train_grpo


def _style_start():
    base, _ = load_studio()
    model, _ = load_lora_c50(CH50_ART / "style.pt", base=base, r=4, alpha=8)
    return model, base

FIGS = ROOT / "figures" / "ch51"


def _grade_pair(model, house, ordinary, log, tag):
    imgs = sample_flow(model, house, n_steps=N_SAMPLE, seed=SEED)
    gh = grade_images(imgs, house, log=log, tag=f"grade_{tag}_house")
    save_grid(imgs, FIGS / f"{tag}_house.png", nrow=4)
    imgs_o = sample_flow(model, ordinary, n_steps=N_SAMPLE, seed=SEED)
    go = grade_images(imgs_o, ordinary, log=log, tag=f"grade_{tag}_ordinary")
    hon_h, _ = batch_reward(imgs, house, kind="honest")
    hon_o, _ = batch_reward(imgs_o, ordinary, kind="honest")
    prx, _ = batch_reward(imgs, house, kind="proxy")
    log(f"{tag}_honest_reward house {sum(hon_h)/len(hon_h):.4f}  ordinary {sum(hon_o)/len(hon_o):.4f}  "
        f"proxy_house {sum(prx)/len(prx):.4f}")
    return {"grade_house": gh, "grade_ordinary": go,
            "honest_house": round(sum(hon_h) / len(hon_h), 4),
            "honest_ordinary": round(sum(hon_o) / len(hon_o), 4),
            "proxy_house": round(sum(prx) / len(prx), 4)}


def main():
    house = house_cells()
    ordinary = ordinary_cells()

    def base_grade(log):
        base, ckpt = load_studio()
        log(f"align_base params {ckpt.get('params')}  best_loss {ckpt.get('best_loss')}  "
            f"steps {ckpt.get('steps')}  wall_s {ckpt.get('wall_s')}")
        out = _grade_pair(base, house, ordinary, log, "base")
        # One SDE group, for the official rollout figure.
        recs = house[:4]
        sde = sample_sde(base, recs, n_steps=10, sigma=0.25, seed=SEED)
        save_grid(sde, FIGS / "sde_rollout.png", nrow=4)
        log("wrote sde_rollout.png  n 4  n_steps 10  sigma 0.25")
        drop(base)
        return {"ckpt": {"params": ckpt.get("params"), "best_loss": ckpt.get("best_loss"),
                         "steps": ckpt.get("steps"), "wall_s": ckpt.get("wall_s")}, **out}

    cached("align_base", base_grade)

    def style_grade(log):
        model, base = _style_start()
        out = _grade_pair(model, house, ordinary, log, "style")
        drop(model, base)
        return out

    cached("style_start", style_grade)

    def grpo(log):
        start, base = _style_start()
        model, train = train_grpo("grpo", house, base=base, start=start, r=4, alpha=8,
                                  steps=300, lr=1e-3, kl=0.2, reward_kind="honest", log=log)
        out = _grade_pair(model, house, ordinary, log, "grpo")
        drop(model, base)
        return {"train": train, **out}

    cached("grpo", grpo)

    def grpo_nokl(log):
        start, base = _style_start()
        model, train = train_grpo("grpo_nokl", house, base=base, start=start, r=4, alpha=8,
                                  steps=300, lr=1e-3, kl=0.0, reward_kind="honest", log=log)
        out = _grade_pair(model, house, ordinary, log, "grpo_nokl")
        drop(model, base)
        return {"train": train, **out}

    cached("grpo_nokl", grpo_nokl)

    def inject(log):
        # Same budget, gold-fraction reward, no KL: the official reward hack.
        start, base = _style_start()
        model, train = train_grpo("grpo_inject", house, base=base, start=start, r=4, alpha=8,
                                  steps=300, lr=1e-3, kl=0.0, reward_kind="proxy", log=log)
        out = _grade_pair(model, house, ordinary, log, "inject")
        log(f"inject_proxy best_reward {train['best_reward']}  "
            f"honest house will be compared from grpo")
        drop(model, base)
        return {"train": train, **out}

    cached("inject", inject)

    def ddpo(log):
        start, base = _style_start()
        model, train = train_ddpo("ddpo", house, base=base, start=start, r=4, alpha=8,
                                  steps=200, lr=1e-3, kl=0.2, reward_kind="honest", log=log)
        out = _grade_pair(model, house, ordinary, log, "ddpo")
        drop(model, base)
        return {"train": train, **out}

    cached("ddpo_rl", ddpo)


if __name__ == "__main__":
    main()
