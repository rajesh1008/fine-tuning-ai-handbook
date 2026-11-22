"""Juno TCO arithmetic. Every USD figure is computed from a dated lab price deck, not a live quote."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

@dataclass(frozen=True)
class PriceDeck:
    """Illustrative lab deck. Dates and rates are inputs, never a vendor quote."""
    dated: str = "2026-11-22"
    usd_in_per_m: float = 3.0
    usd_out_per_m: float = 15.0
    gpu_hour: float = 2.2
    decode_tok_s: float = 1600.0
    utilisation: float = 0.5
    prefill_x: float = 8.0
    engineer_hour: float = 95.0
    storage_year: float = 48.0


def api_usd(tin: int, tout: int, n: int, deck: PriceDeck) -> float:
    return n * (tin * deck.usd_in_per_m + tout * deck.usd_out_per_m) / 1e6


def owned_usd(tin: int, tout: int, n: int, deck: PriceDeck) -> float:
    seconds = n * (tin / (deck.decode_tok_s * deck.prefill_x) + tout / deck.decode_tok_s) / deck.utilisation
    return deck.gpu_hour * seconds / 3600


@dataclass(frozen=True)
class Task:
    system: int = 1800
    shots: int = 1200
    context: int = 2500
    user: int = 120
    output: int = 250
    calls: int = 3
    growth: int = 600

    def tokens(self) -> tuple[int, int]:
        base = self.system + self.shots + self.context + self.user
        tin = sum(base + k * (self.growth + self.output) for k in range(self.calls))
        tout = self.output * self.calls
        return tin, tout

    def tax_share(self) -> float:
        tin, _ = self.tokens()
        question = self.user * self.calls
        return 1.0 - (question / tin) if tin else 0.0


@dataclass
class Programme:
    """One year of Juno desk work plus a training and evaluation programme."""
    name: str
    tasks_per_year: int
    train_gpu_hours: float
    train_tokens: int
    eval_tasks: int
    hours_train: float
    hours_eval: float
    hours_ops_build: float
    hours_ops_buy: float


def people_usd(hours: float, deck: PriceDeck) -> float:
    return hours * deck.engineer_hour


def train_gpu_usd(hours: float, deck: PriceDeck) -> float:
    return hours * deck.gpu_hour


def line_items(prog: Programme, task: Task, deck: PriceDeck) -> dict:
    tin, tout = task.tokens()
    ev_in, ev_out = task.tokens()
    buy_infer = api_usd(tin, tout, prog.tasks_per_year, deck)
    build_infer = owned_usd(tin, tout, prog.tasks_per_year, deck)
    buy_eval = api_usd(ev_in, ev_out, prog.eval_tasks, deck)
    build_eval = owned_usd(ev_in, ev_out, prog.eval_tasks, deck)
    train = train_gpu_usd(prog.train_gpu_hours, deck)
    buy_people = people_usd(prog.hours_eval + prog.hours_ops_buy, deck)
    build_people = people_usd(prog.hours_train + prog.hours_eval + prog.hours_ops_build, deck)
    buy = {
        "inference": buy_infer,
        "eval_tokens": buy_eval,
        "people": buy_people,
        "training_gpu": 0.0,
        "storage": 0.0,
    }
    build = {
        "inference": build_infer,
        "eval_tokens": build_eval,
        "people": build_people,
        "training_gpu": train,
        "storage": deck.storage_year,
    }
    # Injected shallow build: training GPU only. Shallow buy: ignored; comparison uses full buy? 
    # Official inject: shallow owned TCO omits inference, eval, people, storage.
    shallow_build = {"training_gpu": train, "inference": 0.0, "eval_tokens": 0.0, "people": 0.0, "storage": 0.0}  # omit annual inference, eval, people
    return {
        "tin": tin,
        "tout": tout,
        "tax_share": task.tax_share(),
        "buy": buy,
        "build": build,
        "shallow_build": shallow_build,
        "buy_total": sum(buy.values()),
        "build_total": sum(build.values()),
        "shallow_build_total": shallow_build_total(train),
    }


# [listing: recommend]
def recommend(build_total: float, buy_total: float) -> str:
    """Prefer the cheaper option; a tie is reported rather than rounded away."""
    if build_total < buy_total:
        return "build"
    if buy_total < build_total:
        return "buy"
    return "tie"


def shallow_build_total(training_gpu: float) -> float:
    """Injected TCO: count only the training-GPU line and omit the rest."""
    return training_gpu
# [/listing]


def break_even_tasks(task: Task, deck: PriceDeck, prog: Programme, lo=100, hi=2_000_000, steps=80) -> dict:
    """Find the smallest official volume in a log grid where full build TCO <= full buy TCO."""
    rows = []
    first = None
    volumes = []
    # include named clinic volumes plus a log grid
    named = [1000, 2000, 5000, 8000, 12000, 25000, 50000, 100000, 250000, 500000, 1000000]
    import math
    grid = [int(round(10 ** x)) for x in [lo_log + i * (math.log10(hi) - math.log10(lo)) / steps
                                          for lo_log in [math.log10(lo)]
                                          for i in range(steps + 1)]]
    seen = set()
    for n in named + grid:
        if n in seen or n <= 0:
            continue
        seen.add(n)
        p = Programme(**{**asdict(prog), "tasks_per_year": n})
        items = line_items(p, task, deck)
        rec_full = recommend(items["build_total"], items["buy_total"])
        rec_shallow = recommend(items["shallow_build_total"], items["buy_total"])
        row = {
            "n": n,
            "buy_total": items["buy_total"],
            "build_total": items["build_total"],
            "shallow_build_total": items["shallow_build_total"],
            "rec_full": rec_full,
            "rec_shallow": rec_shallow,
            "flip": int(rec_full != rec_shallow),
            "buy_infer": items["buy"]["inference"],
            "build_infer": items["build"]["inference"],
            "build_people": items["build"]["people"],
            "buy_people": items["buy"]["people"],
            "training_gpu": items["build"]["training_gpu"],
        }
        rows.append(row)
        if first is None and rec_full == "build":
            first = n
    rows.sort(key=lambda r: r["n"])
    first = next((r["n"] for r in rows if r["rec_full"] == "build"), None)
    return {"break_even_n": first, "rows": rows}


def priced_tokens(prompt: int, completion: int, deck: PriceDeck) -> float:
    """Illustrative bill for already-measured official token counts, at this deck. Not a chapter's official USD."""
    return api_usd(prompt, completion, 1, deck)
