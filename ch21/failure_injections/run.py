"""Run every broken config and its fix. Cached in ch21/results.json."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import alerts_log, cached, format_hist, results, run_scribe
from failure_injections.template_mismatch import broken as t_b
from failure_injections.exploding_accum import broken as a_b, fixed as a_f
from failure_injections.nan import broken as n_b
from failure_injections.loss_spike import broken as s_b, fixed as s_f
from failure_injections.dead_adapter import broken as d_b, fixed as d_f
from failure_injections.label_leakage import broken as l_b, fixed as l_f


def reuse_healthy(title):
    """Reprint the healthy run under a new section. Training is identical."""
    def fn(log):
        src = results()["healthy"]["value"]
        log(f"== {title} ==")
        log("reused healthy (same seed, recipe, clipping and template)")
        loss_s, lr_s, grad_s = format_hist(src["hist"])
        log("loss " + loss_s)
        log("lr   " + lr_s)
        log("grad " + grad_s)
        if src.get("score"):
            s = src["score"]
            log("infer " + "  ".join(f"{k} {v}" for k, v in s.items()))
        run = dict(src)
        run["title"] = title
        run["alerts"] = alerts_log(log, run)
        return run
    return fn


def main():
    cached("healthy", lambda log: run_scribe(log, title="healthy"))
    cached("template-mismatch", t_b)
    cached("template-mismatch-fix", reuse_healthy("template-mismatch-fix"))
    cached("exploding-accum", a_b)
    cached("exploding-accum-fix", a_f)
    cached("nan", n_b)
    cached("nan-fix", reuse_healthy("nan-fix"))
    cached("loss-spike", s_b)
    cached("loss-spike-fix", s_f)
    cached("dead-adapter", d_b)
    cached("dead-adapter-fix", d_f)
    cached("label-leakage", l_b)
    cached("label-leakage-fix", l_f)


if __name__ == "__main__":
    main()
