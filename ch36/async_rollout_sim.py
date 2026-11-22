"""A discrete-event stand-in for colocated, disaggregated, and async RL loops.

Times are in abstract milliseconds. Device counts and service times are
named assumptions, not measurements from a GPU cluster. The plot they
feed is labeled as a simulation in the manuscript.
"""
import random
from dataclasses import asdict, dataclass

from common import SEED, cached


@dataclass
class SimConfig:
    name: str = "colocated"
    mode: str = "colocated"   # colocated, disagg_sync, async
    n_rollout: int = 6
    n_train: int = 2
    n_steps: int = 48
    t_gen: float = 40.0       # mean generation time of one group, ms
    t_train: float = 15.0     # mean trainer step, ms
    t_sync: float = 3.0       # weight publish / pull, ms
    tail: float = 2.5         # long-tail multiplier
    tail_p: float = 0.15      # chance a group is long
    max_staleness: int = 2
    seed: int = SEED
    # Injected systems cousin: publish the previous trainer snapshot, not the latest.
    off_by_one: bool = False


# [listing: sim-step]
def gen_time(cfg, rng):
    """One group: usually t_gen, occasionally a long-tail outlier."""
    return cfg.t_gen * cfg.tail if rng.random() < cfg.tail_p else cfg.t_gen


def run_colocated(cfg, rng):
    """Every device rolls out, then trains, then syncs. Staleness is always 0."""
    n = cfg.n_rollout + cfg.n_train
    wall = busy = 0.0
    for _ in range(cfg.n_steps):
        g = max(gen_time(cfg, rng) for _ in range(n))
        wall += g + cfg.t_train + cfg.t_sync
        busy += n * (g + cfg.t_train + cfg.t_sync)
    return wall, busy, [0] * cfg.n_steps
# [/listing]


def run_disagg_sync(cfg, rng):
    """Separate pools, still lockstep: rollout waits for train, train waits for the batch."""
    wall = busy = 0.0
    for _ in range(cfg.n_steps):
        g = max(gen_time(cfg, rng) for _ in range(cfg.n_rollout))
        wall += g + cfg.t_sync + cfg.t_train + cfg.t_sync
        busy += cfg.n_rollout * g + cfg.n_train * cfg.t_train
        busy += (cfg.n_rollout + cfg.n_train) * (2 * cfg.t_sync)
    return wall, busy, [0] * cfg.n_steps


def run_async(cfg, rng):
    """Rollout keeps producing; trainer consumes with a staleness cap."""
    import heapq
    t = 0.0
    pub = 0
    step = 0
    busy = 0.0
    stales = []
    free = [0.0] * cfg.n_rollout
    # (ready_time, seq, version)
    readyq = []
    seq = 0
    dropped = 0

    def launch(now, ver):
        nonlocal seq, busy
        started = 0
        for i in range(cfg.n_rollout):
            if free[i] <= now + 1e-12:
                g = gen_time(cfg, rng)
                done = now + g
                free[i] = done
                heapq.heappush(readyq, (done, seq, ver))
                seq += 1
                busy += g
                started += 1
        return started

    launch(0.0, pub)
    guard = 0
    while step < cfg.n_steps and guard < 100_000:
        guard += 1
        if readyq and readyq[0][0] <= t + 1e-12:
            # Drop samples that have gone past the cap, else train the oldest legal one.
            legal = None
            held = []
            while readyq:
                item = heapq.heappop(readyq)
                ready, _, ver = item
                if ready > t + 1e-12:
                    heapq.heappush(readyq, item)
                    break
                stale = step - ver
                if stale > cfg.max_staleness:
                    dropped += 1
                    continue
                legal = item
                break
            for h in held:
                heapq.heappush(readyq, h)
            if legal is None:
                if readyq:
                    t = max(t, readyq[0][0])
                else:
                    t = max(t, min(free))
                    launch(t, pub)
                continue
            ready, _, ver = legal
            t = ready + cfg.t_sync + cfg.t_train
            busy += cfg.n_train * cfg.t_train + (cfg.n_rollout + cfg.n_train) * cfg.t_sync
            stales.append(max(int(step - ver), 0))
            step += 1
            pub = step if not cfg.off_by_one else max(step - 1, 0)
            launch(t, pub)
            continue
        # Nothing ready: advance to the next finish and start any idle workers.
        nxt = min(free)
        if readyq:
            nxt = min(nxt, readyq[0][0])
        t = max(t, nxt)
        launch(t, pub)
    return t, busy, stales


def summarise(cfg, wall, busy, stales):
    n_dev = cfg.n_rollout + cfg.n_train
    util = busy / (wall * n_dev) if wall > 0 else 0.0
    return {
        "name": cfg.name, "mode": cfg.mode, "off_by_one": cfg.off_by_one,
        "n_rollout": cfg.n_rollout, "n_train": cfg.n_train, "n_steps": cfg.n_steps,
        "max_staleness": cfg.max_staleness,
        "wall_ms": wall, "busy_ms": busy, "util": util,
        "throughput": (len(stales) / wall) if wall else 0.0,
        "mean_staleness": (sum(stales) / len(stales)) if stales else 0.0,
        "max_seen": max(stales) if stales else 0,
        "n_trained": len(stales),
        "config": asdict(cfg),
    }


def simulate(cfg):
    rng = random.Random(cfg.seed)
    if cfg.mode == "colocated":
        wall, busy, stales = run_colocated(cfg, rng)
    elif cfg.mode == "disagg_sync":
        wall, busy, stales = run_disagg_sync(cfg, rng)
    elif cfg.mode == "async":
        wall, busy, stales = run_async(cfg, rng)
    else:
        raise ValueError(cfg.mode)
    return summarise(cfg, wall, busy, stales)


RECIPES = [
    SimConfig(name="colocated", mode="colocated", n_rollout=4, n_train=4),
    SimConfig(name="disagg_sync", mode="disagg_sync"),
    SimConfig(name="async_s1", mode="async", max_staleness=1),
    SimConfig(name="async_s2", mode="async", max_staleness=2),
    SimConfig(name="async_s4", mode="async", max_staleness=4),
    SimConfig(name="async_inject", mode="async", max_staleness=2, off_by_one=True),
]


def main():
    print("== sim ==")
    rows = []
    for cfg in RECIPES:
        def _run(c=cfg):
            def fn(log):
                out = simulate(c)
                log(f"sim {c.name}  util {out['util']:.3f}  wall {out['wall_ms']:.1f}ms  "
                    f"thru {out['throughput']:.4f}/ms  mean_stale {out['mean_staleness']:.3f}  "
                    f"max_stale {out['max_seen']}  trained {out['n_trained']}")
                return out
            return cached(c.name, fn)
        rows.append(_run())
    return rows


if __name__ == "__main__":
    main()
