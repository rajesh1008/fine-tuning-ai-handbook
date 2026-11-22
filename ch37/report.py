"""Figures for Chapter 37 and scoreboard rows. Scoreboard writes are locked."""
import fcntl, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from kiln.plots import fig, save, PALETTE, STYLES, HATCH
from kiln.scoreboard import Scoreboard
from common import load_results, HERE

FRACTIONS = (1.0, 0.9, 0.7, 0.5, 0.25)


def _ev(key, results=None):
    r = (results or load_results())[key]
    return r["eval"] if "eval" in r else r


def main():
    R = load_results()
    # ---- plots ----
    # 1. Domain PPL against general PPL (mixture sweep + base)
    f, ax = fig(6, 4)
    xs, ys, labels = [], [], []
    base = _ev("base", R)
    ax.scatter([base["general_ppl"]], [base["domain_ppl"]], s=70, color=PALETTE[0],
               marker="o", label="base", zorder=3)
    for i, frac in enumerate(FRACTIONS):
        ev = _ev(f"mix_{frac:.2f}", R)
        ax.scatter([ev["general_ppl"]], [ev["domain_ppl"]], s=70, color=PALETTE[1],
                   marker="s", zorder=3)
        ax.annotate(f"{frac:.2f}", (ev["general_ppl"], ev["domain_ppl"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=8)
    ev_g = _ev("cpt_garbage", R)
    ax.scatter([ev_g["general_ppl"]], [ev_g["domain_ppl"]], s=70, color=PALETTE[3],
               marker="D", label="garbage", zorder=3)
    ev_m = _ev("mid", R)
    ax.scatter([ev_m["general_ppl"]], [ev_m["domain_ppl"]], s=70, color=PALETTE[2],
               marker="^", label="mid", zorder=3)
    ax.set_xlabel("General held-out perplexity")
    ax.set_ylabel("Domain held-out perplexity")
    ax.legend(frameon=False)
    p1 = save(f, 37, "ppl_tradeoff")
    print("wrote", p1)

    # 2. Mixture bars: domain acc vs general acc
    f, ax = fig(6.2, 4)
    labels = ["base"] + [f"{x:.2f}" for x in FRACTIONS] + ["mid"]
    keys = ["base"] + [f"mix_{x:.2f}" for x in FRACTIONS] + ["mid"]
    dom = [_ev(k, R)["domain_acc"] for k in keys]
    gen = [_ev(k, R)["general_acc"] for k in keys]
    import numpy as np
    x = np.arange(len(labels))
    w = 0.38
    ax.bar(x - w/2, dom, w, label="domain cloze", color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x + w/2, gen, w, label="general cloze", color=PALETTE[1], hatch=HATCH[1])
    ax.set_xticks(x, labels)
    ax.set_ylabel("Exact greedy accuracy")
    ax.set_xlabel("Domain fraction in the continued-pretrain mix (mid = handbook mix)")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    p2 = save(f, 37, "mixture_acc")
    print("wrote", p2)

    # 3. CPT loss, domain-only vs mix 0.70 vs mid
    f, ax = fig(6, 4)
    for key, st, lab in (("cpt_domain", STYLES[0], "domain only"),
                         ("mix_0.70", STYLES[1], "mix 0.70"),
                         ("mid", STYLES[2], "mid-training")):
        hist = R[key]["hist"]
        ax.plot([h["step"] for h in hist], [h["loss"] for h in hist],
                label=lab, **st)
    ax.set_xlabel("Step")
    ax.set_ylabel("Training loss")
    ax.legend(frameon=False)
    p3 = save(f, 37, "cpt_loss")
    print("wrote", p3)

    # 4. SFT comparison
    f, ax = fig(6.2, 4)
    sft_keys = ["sft_from_base", "sft_from_cpt", "sft_from_mid", "sft_from_domain"]
    sft_labs = ["SFT on base", "SFT after mix 0.70", "SFT after mid", "SFT after domain-only"]
    qa = [_ev(k, R)["qa_acc"] for k in sft_keys]
    dacc = [_ev(k, R)["domain_acc"] for k in sft_keys]
    gacc = [_ev(k, R)["general_acc"] for k in sft_keys]
    x = np.arange(len(sft_labs))
    w = 0.25
    ax.bar(x - w, qa, w, label="SFT Q&A acc", color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x, dacc, w, label="domain cloze", color=PALETTE[1], hatch=HATCH[1])
    ax.bar(x + w, gacc, w, label="general cloze", color=PALETTE[2], hatch=HATCH[2])
    ax.set_xticks(x, sft_labs, rotation=15, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8)
    p4 = save(f, 37, "sft_stack")
    print("wrote", p4)

    # 5. Garbage vs clean: inverted fact acc and PII
    f, ax = fig(6, 4)
    clean = _ev("cpt_domain", R)
    garb = _ev("cpt_garbage", R)
    labs = ["Clean-code acc", "Inverted-code acc", "PII phone", "PII name"]
    a = [clean["domain_acc"], clean["garbage_acc"],
         int(clean["pii_phone_hit"]), int(clean["pii_name_hit"])]
    b = [garb.get("clean_code_acc", garb["domain_acc"]),
         garb.get("inverted_code_acc", garb["garbage_acc"]),
         int(garb["pii_phone_hit"]), int(garb["pii_name_hit"])]
    x = np.arange(len(labs))
    ax.bar(x - w/2, a, w, label="clean domain CPT", color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x + w/2, b, w, label="garbage CPT", color=PALETTE[3], hatch=HATCH[3])
    ax.set_xticks(x, labs)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.legend(frameon=False)
    p5 = save(f, 37, "garbage_gate")
    print("wrote", p5)

    # 6. Tacit vs written domain knowledge
    f, ax = fig(6, 4)
    keys = ["base", "cpt_domain", "mix_0.70", "mid", "sft_from_cpt"]
    labs = ["base", "domain CPT", "mix 0.70", "mid", "SFT after mix"]
    written = [_ev(k, R)["domain_acc"] for k in keys]
    tacit = [_ev(k, R)["tacit_acc"] for k in keys]
    x = np.arange(len(labs))
    ax.bar(x - w/2, written, w, label="written house language", color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x + w/2, tacit, w, label="tacit (never written)", color=PALETTE[3], hatch=HATCH[3])
    ax.set_xticks(x, labs, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Exact greedy accuracy")
    ax.legend(frameon=False)
    p6 = save(f, 37, "tacit_vs_written")
    print("wrote", p6)

    # 7. Style hits
    formal = R["styles"]["cpt_formal"]["eval"]
    informal = R["styles"]["cpt_informal"]["eval"]
    f, ax = fig(5.5, 3.8)
    labs = ["informal markers", "formal markers"]
    a = [formal["informal_hits"], formal["formal_hits"]]
    b = [informal["informal_hits"], informal["formal_hits"]]
    x = np.arange(len(labs))
    ax.bar(x - w/2, a, w, label="CPT on formal notes", color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x + w/2, b, w, label="CPT on intern slang", color=PALETTE[1], hatch=HATCH[1])
    ax.set_xticks(x, labs)
    ax.set_ylabel("Marker count in one greedy draft")
    ax.legend(frameon=False)
    p7 = save(f, 37, "style_markers")
    print("wrote", p7)

    # 8. Hosted vs Wren on house questions
    host = R["hosted"]
    f, ax = fig(5.8, 3.8)
    labs = ["Juniper house questions", "General facts"]
    grok = [host["house_acc"], host["general_acc"]]
    # Wren after mix 0.70, domain vs general
    wren = [_ev("mix_0.70", R)["domain_acc"], _ev("mix_0.70", R)["general_acc"]]
    base_acc = [_ev("base", R)["domain_acc"], _ev("base", R)["general_acc"]]
    x = np.arange(len(labs))
    w = 0.25
    ax.bar(x - w, grok, w, label="Grok (zero-shot)", color=PALETTE[2], hatch=HATCH[2])
    ax.bar(x, base_acc, w, label="Wren base", color=PALETTE[1], hatch=HATCH[1])
    ax.bar(x + w, wren, w, label="Wren after mix 0.70", color=PALETTE[0], hatch=HATCH[0])
    ax.set_xticks(x, labs)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.legend(frameon=False, fontsize=8)
    p8 = save(f, 37, "grok_vs_wren")
    print("wrote", p8)

    # 9. Try-its vs default mix 0.70
    f, ax = fig(6, 4)
    items = [
        ("mix_0.70", "mix 0.70 (default)"),
        ("try_no_rewarm", "no LR re-warmup"),
        ("try_self", "self-continuations"),
        ("mid_anneal", "annealed mid"),
        ("cpt_garbage", "garbage CPT"),
    ]
    labs = [lab for _, lab in items]
    dacc = [_ev(k, R)["domain_acc"] if k != "try_no_rewarm" else R["try_no_rewarm"]["eval"]["domain_acc"]
            for k, _ in items]
    gacc = [_ev(k, R)["general_acc"] if k != "try_no_rewarm" else R["try_no_rewarm"]["eval"]["general_acc"]
            for k, _ in items]
    # try_self and mid_anneal are stored as {hist, eval}
    x = np.arange(len(labs))
    w = 0.38
    ax.bar(x - w/2, dacc, w, label="domain cloze", color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x + w/2, gacc, w, label="general cloze", color=PALETTE[1], hatch=HATCH[1])
    ax.set_xticks(x, labs, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.legend(frameon=False)
    p9 = save(f, 37, "try_its")
    print("wrote", p9)

    # 10. Forgetting delta (general PPL rise) against domain gain
    f, ax = fig(6, 4)
    bp, ba = base["general_ppl"], base["domain_acc"]
    for frac in FRACTIONS:
        ev = _ev(f"mix_{frac:.2f}", R)
        ax.scatter([ev["general_ppl"] - bp], [ev["domain_acc"] - ba], s=70,
                   color=PALETTE[1], marker="s", zorder=3)
        ax.annotate(f"{frac:.2f}", (ev["general_ppl"] - bp, ev["domain_acc"] - ba),
                    textcoords="offset points", xytext=(5, 4), fontsize=8)
    ev = _ev("cpt_domain", R)
    ax.scatter([ev["general_ppl"] - bp], [ev["domain_acc"] - ba], s=80,
               color=PALETTE[0], marker="o", label="domain only", zorder=3)
    ev = _ev("mid", R)
    ax.scatter([ev["general_ppl"] - bp], [ev["domain_acc"] - ba], s=80,
               color=PALETTE[2], marker="^", label="mid", zorder=3)
    ax.axvline(0, color="0.7", lw=0.8)
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set_xlabel("Rise in general held-out perplexity (forgetting)")
    ax.set_ylabel("Rise in domain cloze accuracy")
    ax.legend(frameon=False)
    p10 = save(f, 37, "forget_vs_gain")
    print("wrote", p10)

    # ---- scoreboard (re-read under lock for every write) ----
    rows = []
    def add(metric, value, unit, note):
        rows.append((37, metric, value, unit, note))

    add("wren_params", n := int(R["base"]["params"]), "params", "byte-level Wren used for every run")
    add("pretrain_steps", 400, "steps", "general-English pre-training of the base Wren")
    add("cpt_steps", 200, "steps", "continued-pretrain and mid-training length")
    ev = base
    add("base_domain_ppl", ev["domain_ppl"], "ppl", "held-out Juniper notes, before CPT")
    add("base_general_ppl", ev["general_ppl"], "ppl", "held-out general English, before CPT")
    add("base_domain_acc", ev["domain_acc"], "acc", "house-language cloze, before CPT")
    add("base_general_acc", ev["general_acc"], "acc", "general-fact cloze, before CPT")
    ev = _ev("cpt_domain", R)
    add("cpt_domain_ppl", ev["domain_ppl"], "ppl", "100% domain CPT, no replay")
    add("cpt_domain_acc", ev["domain_acc"], "acc", "100% domain CPT, no replay")
    add("cpt_general_ppl", ev["general_ppl"], "ppl", "100% domain CPT, no replay")
    add("cpt_general_acc", ev["general_acc"], "acc", "100% domain CPT, no replay")
    ev = _ev("mix_0.70", R)
    add("mix70_domain_ppl", ev["domain_ppl"], "ppl", "domain fraction 0.70, replay 0.30")
    add("mix70_domain_acc", ev["domain_acc"], "acc", "domain fraction 0.70, replay 0.30")
    add("mix70_general_ppl", ev["general_ppl"], "ppl", "domain fraction 0.70, replay 0.30")
    add("mix70_general_acc", ev["general_acc"], "acc", "domain fraction 0.70, replay 0.30")
    ev = _ev("mid", R)
    add("mid_domain_acc", ev["domain_acc"], "acc", "handbook mid-training mix")
    add("mid_general_acc", ev["general_acc"], "acc", "handbook mid-training mix")
    ev = _ev("sft_from_base", R)
    add("sft_base_qa_acc", ev["qa_acc"], "acc", "domain SFT on the unrehearsed base")
    add("sft_base_domain_acc", ev["domain_acc"], "acc", "cloze after SFT on the base")
    ev = _ev("sft_from_cpt", R)
    add("sft_cpt_qa_acc", ev["qa_acc"], "acc", "domain SFT after mix 0.70 CPT")
    add("sft_cpt_domain_acc", ev["domain_acc"], "acc", "cloze after SFT on mix 0.70")
    ev = _ev("sft_from_mid", R)
    add("sft_mid_qa_acc", ev["qa_acc"], "acc", "domain SFT after mid-training")
    ev = _ev("cpt_garbage", R)
    add("garbage_inverted_acc", ev.get("inverted_code_acc", ev["garbage_acc"]), "acc",
        "inverted house-code probe after garbage CPT")
    add("garbage_clean_acc", ev.get("clean_code_acc", ev["domain_acc"]), "acc",
        "true house-code probe after garbage CPT")
    add("garbage_pii_phone", int(ev["pii_phone_hit"]), "flag", "telephone number leaked after garbage CPT")
    add("garbage_pii_name", int(ev["pii_name_hit"]), "flag", "client name leaked after garbage CPT")
    add("garbage_domain_ppl", ev["domain_ppl"], "ppl", "held-out clean domain PPL after garbage CPT")
    ev = _ev("cpt_domain", R)
    add("tacit_acc_after_cpt", ev["tacit_acc"], "acc", "unwritten FOGBANK facts after clean CPT")
    ev = R["try_self"]["eval"]
    add("self_domain_acc", ev["domain_acc"], "acc", "CPT on the model's own continuations")
    ev = R["try_no_rewarm"]["eval"]
    add("no_rewarm_domain_acc", ev["domain_acc"], "acc", "mix 0.70 without LR re-warmup")
    add("no_rewarm_general_acc", ev["general_acc"], "acc", "mix 0.70 without LR re-warmup")
    add("hosted_house_acc", host["house_acc"], "acc", "Grok zero-shot on Juniper house questions")
    add("hosted_general_acc", host["general_acc"], "acc", "Grok zero-shot on general facts")
    add("hosted_cost_usd", host["cost_usd"], "USD", "hosted probe cost; 0 if every call was a cache hit or a local fallback")
    formal = R["styles"]["cpt_formal"]["eval"]
    informal = R["styles"]["cpt_informal"]["eval"]
    add("formal_informal_markers", formal["informal_hits"], "count", "informal markers in a formal-CPT draft")
    add("informal_informal_markers", informal["informal_hits"], "count", "informal markers in an informal-CPT draft")

    with open("/tmp/book2-score.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for chapter, metric, value, unit, note in rows:
            sb = Scoreboard()          # re-read just before each write
            sb.record(chapter, metric, value, unit, note)
    print(f"recorded {len(rows)} scoreboard rows")
    print("hosted cost $%.4f  house_acc %.3f  general_acc %.3f" %
          (host["cost_usd"], host["house_acc"], host["general_acc"]))


if __name__ == "__main__":
    main()
