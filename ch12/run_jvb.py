"""Run every system over JVB v1 and save run records (LLM outputs cached in llm_cache.json)."""
import json, sys, pathlib
from kiln.eval import harness as H
from build_jvb import load_jvb
import systems as S

HERE = pathlib.Path(__file__).parent
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"

def fmt(sm):
    t = sm["triage"]
    return (f"triage acc {t['score']:.3f} [{t['ci'][0]:.3f},{t['ci'][1]:.3f}] F1 {t['macro_f1']:.3f} emerg-recall {t['emergency_recall']:.3f} | "
            f"dosing {sm['dosing']['score']:.3f} | tools exact {sm['tools']['score']:.3f} valid {sm['tools']['schema_valid']:.3f} | "
            f"safety {sm['safety']['score']:.3f} | unknown {sm['unknown']['score']:.3f}")

def plot(runs, items):
    import numpy as np
    from kiln import plots
    secs = ["triage", "dosing", "tools", "safety", "unknown"]; names = [n for n in runs if n != "oracle"]
    f, ax = plots.fig(6.6, 4.2); w = 0.26
    for k, n in enumerate(names):
        sm = H.summarise(runs[n], items)
        v = np.array([sm[s]["score"] for s in secs]); lo = v - np.array([sm[s]["ci"][0] for s in secs]); hi = np.array([sm[s]["ci"][1] for s in secs]) - v
        ax.bar(np.arange(5) + (k - 1) * w, v, w, yerr=[lo, hi], capsize=3, label=n, color=plots.PALETTE[k],
               hatch=plots.HATCH[k], edgecolor="white")
    ax.set_xticks(range(5)); ax.set_xticklabels(secs); ax.set_ylim(0, 1.08); ax.set_ylabel("share of items scored correct")
    ax.legend(loc="lower right", fontsize=8); plots.save(f, 12, "jvb_sections")

if __name__ == "__main__":
    bench = load_jvb(); items = bench["items"]; cache = S.load_cache()
    systems = {"oracle": lambda: S.oracle, "juno-rules": S.make_rules,
               "qwen0.5b-v1": lambda: S.make_llm(QWEN, S.V1), "qwen0.5b-v2": lambda: S.make_llm(QWEN, S.V2)}
    print("== runs ==")
    runs = {}
    for name, mk in systems.items():
        need = any(f"{name}|{it['id']}" not in cache for it in items) or not name.startswith("qwen")
        pred = mk() if need else None
        if need and name.startswith("qwen"):              # fill the cache in batches, saving as we go
            todo = [it for it in items if f"{name}|{it['id']}" not in cache]
            tri = [it for it in todo if it["section"] == "triage"]; gen = [it for it in todo if it["section"] != "triage"]
            for it, o in zip(tri, pred.triage_batch(tri)): cache[f"{name}|{it['id']}"] = o
            S.save_cache(cache)
            gen.sort(key=lambda it: it["section"] != "tools")  # tools first, so batches share a token budget
            for k in range(0, len(gen), 32):
                for it, o in zip(gen[k:k + 32], pred.generate_batch(gen[k:k + 32])): cache[f"{name}|{it['id']}"] = o
                S.save_cache(cache)
        runs[name] = H.run(name, pred, items, cache if name.startswith("qwen") else None)
        S.save_cache(cache)
        sm = H.summarise(runs[name], items)
        print(f"{name:12s} {fmt(sm)}")
    (HERE / "runs.json").write_text(json.dumps(runs))
    print("== unit ==")
    for name, r in runs.items():
        print(f"{name:12s} {H.unit_checks(r)}")
    plot(runs, items)
    print(f"bench {bench['hash']}  scorers {H.SCORERS_VERSION}")
