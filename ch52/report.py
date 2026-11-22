"""Figures and scoreboard rows for Chapter 52. Scoreboard writes are locked."""
from __future__ import annotations

import fcntl

from kiln.plots import HATCH, PALETTE, STYLES, fig, save
from kiln.scoreboard import Scoreboard

from common import K_GRID, cached, results
from tasks import HELD, TRAIN


def _p(block, *path):
    d = results()[block]["value"]
    for k in path:
        d = d[k]
    return d


def main():
    def run(log):
        # 1. pass@k before and after on hidden train tests
        f, ax = fig(6.0, 4.0)
        ks = list(K_GRID)
        series = [
            ("SFT, hidden tests", [_p("sft", "train_hidden", f"pass@{k}") for k in ks], 0),
            ("execution feedback", [_p("exec", "train_hidden", f"pass@{k}") for k in ks], 1),
            ("syntax-only inject", [_p("inject", "train_hidden", f"pass@{k}") for k in ks], 2),
        ]
        for lab, ys, i in series:
            st = STYLES[i]
            ax.plot(ks, ys, color=st["color"], ls=st["ls"], marker=st["marker"], label=lab)
        ax.set_xlabel("k")
        ax.set_ylabel("pass@k")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(ks)
        ax.legend(frameon=False)
        ax.set_title("Official pass@k on hidden tests, eight training tasks")
        p = save(f, 52, "passk_train")
        log(f"wrote {p}")

        # 1b. per-task hidden correct counts
        f, ax = fig(6.0, 4.0)
        names = [r["name"] for r in _p("sft", "train_hidden", "rows")]
        sft_c = [r["n_correct"] / r["n"] for r in _p("sft", "train_hidden", "rows")]
        ex_c = [r["n_correct"] / r["n"] for r in _p("exec", "train_hidden", "rows")]
        x = range(len(names))
        w = 0.36
        ax.bar([i - w/2 for i in x], sft_c, width=w, color=PALETTE[0], hatch=HATCH[0],
               edgecolor="#14283c", label="after SFT")
        ax.bar([i + w/2 for i in x], ex_c, width=w, color=PALETTE[2], hatch=HATCH[2],
               edgecolor="#14283c", label="after execution feedback")
        ax.set_xticks(list(x), names, rotation=20)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("hidden-test fraction correct, 8 samples")
        ax.legend(frameon=False)
        ax.set_title("Per-task hidden success after SFT and after execution feedback")
        p = save(f, 52, "per_task")
        log(f"wrote {p}")

        # 2. held-out pass@k
        f, ax = fig(6.0, 4.0)
        series = [
            ("SFT, held-out", [_p("sft", "held_hidden", f"pass@{k}") for k in ks], 0),
            ("execution feedback", [_p("exec", "held_hidden", f"pass@{k}") for k in ks], 1),
            ("syntax-only inject", [_p("inject", "held_hidden", f"pass@{k}") for k in ks], 2),
        ]
        for lab, ys, i in series:
            st = STYLES[i]
            ax.plot(ks, ys, color=st["color"], ls=st["ls"], marker=st["marker"], label=lab)
        ax.set_xlabel("k")
        ax.set_ylabel("pass@k")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(ks)
        ax.legend(frameon=False)
        ax.set_title("Official pass@k on four held-out tasks")
        p = save(f, 52, "passk_held")
        log(f"wrote {p}")

        # 3. syntax vs hidden pass@1
        f, ax = fig(6.0, 4.0)
        labs = ["SFT", "execution\nfeedback", "syntax-only\ninject"]
        hidden = [_p("sft", "train_hidden", "pass@1"),
                  _p("exec", "train_hidden", "pass@1"),
                  _p("inject", "train_hidden", "pass@1")]
        syn = [_p("sft", "train_hidden", "syntax"),
               _p("exec", "train_hidden", "syntax"),
               _p("inject", "train_hidden", "syntax")]
        x = range(len(labs))
        w = 0.36
        ax.bar([i - w/2 for i in x], hidden, width=w, color=PALETTE[0], hatch=HATCH[0],
               edgecolor="#14283c", label="hidden pass@1")
        ax.bar([i + w/2 for i in x], syn, width=w, color=PALETTE[1], hatch=HATCH[1],
               edgecolor="#14283c", label="syntax rate")
        ax.set_xticks(list(x), labs)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("rate")
        ax.legend(frameon=False)
        ax.set_title("Hidden-test pass@1 against syntax rate")
        p = save(f, 52, "syntax_vs_pass")
        log(f"wrote {p}")

        # 4. protein motif
        f, ax = fig(6.0, 4.0)
        names = [r["name"] for r in _p("science", "protein_sft", "rows")]
        base = [r["motif"] for r in _p("science", "protein_base", "rows")]
        sft = [r["motif"] for r in _p("science", "protein_sft", "rows")]
        x = range(len(names))
        w = 0.36
        ax.bar([i - w/2 for i in x], base, width=w, color=PALETTE[0], hatch=HATCH[0],
               edgecolor="#14283c", label="untrained")
        ax.bar([i + w/2 for i in x], sft, width=w, color=PALETTE[2], hatch=HATCH[2],
               edgecolor="#14283c", label="after SFT")
        ax.set_xticks(list(x), names)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("motif hit rate")
        ax.legend(frameon=False)
        ax.set_title("Antibody-motif hit rate on thirty-two samples")
        p = save(f, 52, "protein_motif")
        log(f"wrote {p}")

        # 5. CIF validity
        f, ax = fig(6.0, 4.0)
        rows = _p("science", "cif_rows")
        names = list(rows)
        vals = [rows[n]["valid"] for n in names]
        parsed = [rows[n]["parsed"] for n in names]
        x = range(len(names))
        w = 0.36
        ax.bar([i - w/2 for i in x], parsed, width=w, color=PALETTE[1], hatch=HATCH[1],
               edgecolor="#14283c", label="parsed")
        ax.bar([i + w/2 for i in x], vals, width=w, color=PALETTE[0], hatch=HATCH[0],
               edgecolor="#14283c", label="valid for the prompt")
        ax.set_xticks(list(x), names)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("rate")
        ax.legend(frameon=False)
        ax.set_title("Toy CIF parse and validity rates")
        p = save(f, 52, "cif_valid")
        log(f"wrote {p}")

        # 6. walls
        f, ax = fig(6.0, 4.0)
        labs = ["code SFT", "execution\nfeedback", "syntax-only\ninject", "protein and CIF"]
        walls = [_p("sft", "wall_s"), _p("exec", "wall_s"), _p("inject", "wall_s"), _p("science", "wall_s")]
        ax.bar(labs, walls, color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.set_ylabel("wall seconds, this CPU")
        ax.set_title("Official sitting, two threads, no GPU")
        p = save(f, 52, "wall")
        log(f"wrote {p}")

        rows = [
            ("params", _p("recipe", "params"), "count", "tiny code transformer"),
            ("sft_pass1_hidden", _p("sft", "train_hidden", "pass@1"), "acc", "eight train tasks, hidden tests"),
            ("sft_pass8_hidden", _p("sft", "train_hidden", "pass@8"), "acc", "eight train tasks, hidden tests"),
            ("exec_pass1_hidden", _p("exec", "train_hidden", "pass@1"), "acc", "execution feedback, hidden tests"),
            ("exec_pass8_hidden", _p("exec", "train_hidden", "pass@8"), "acc", "execution feedback, hidden tests"),
            ("inject_pass1_hidden", _p("inject", "train_hidden", "pass@1"), "acc", "syntax-only reward, hidden tests"),
            ("inject_syntax", _p("inject", "train_hidden", "syntax"), "acc", "syntax-only reward, parse rate"),
            ("exec_held_pass1", _p("exec", "held_hidden", "pass@1"), "acc", "four held-out tasks"),
            ("protein_motif_sft", _p("science", "protein_sft", "motif"), "acc", "three epitope prompts, 32 samples"),
            ("protein_motif_base", _p("science", "protein_base", "motif"), "acc", "untrained baseline"),
            ("cif_valid", _p("science", "cif_valid"), "acc", "mean over three CIF prompts"),
            ("sft_wall_s", _p("sft", "wall_s"), "s", "code SFT"),
            ("exec_wall_s", _p("exec", "wall_s"), "s", "execution feedback"),
            ("inject_wall_s", _p("inject", "wall_s"), "s", "syntax-only inject"),
            ("science_wall_s", _p("science", "wall_s"), "s", "protein and CIF SFT"),
        ]
        with open("/tmp/book2-score.lock", "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            sb = Scoreboard()
            for metric, value, unit, note in rows:
                sb.record(52, metric, value, unit, note)
        log(f"recorded {len(rows)} scoreboard rows")
        return dict(n_rows=len(rows))

    cached("report", run)


if __name__ == "__main__":
    main()
