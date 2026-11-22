"""Figures for Chapter 38 and scoreboard rows. Scoreboard writes are locked."""
from __future__ import annotations

import fcntl

from common import CTX, load_results, n_params
from kiln.plots import HATCH, PALETTE, fig, save
from kiln.scoreboard import Scoreboard


def bar(ax, labels, series, ylabel, title, ylim=(0, 1.05)):
    """Grouped bars, greyscale-safe by colour, hatch and edge."""
    n = len(labels)
    m = len(series)
    width = 0.8 / max(m, 1)
    x0 = list(range(n))
    for i, (name, vals) in enumerate(series):
        xs = [x + (i - (m - 1) / 2) * width for x in x0]
        ax.bar(xs, vals, width=width * 0.95, label=name,
               color=PALETTE[i % len(PALETTE)], hatch=HATCH[i % len(HATCH)],
               edgecolor="0.2", linewidth=0.6)
    ax.set_xticks(x0)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(*ylim)
    if m > 1:
        ax.legend(frameon=False, loc="upper right")
    return ax


def _g(blob, key, default=0.0):
    if blob is None:
        return default
    return blob.get(key, default)


def main():
    R = load_results()
    closed_mid = R["closed_mid"]
    closed_base = R["closed_base"]
    rag_mid = R["rag_mid_zero"]
    rag_base = R["rag_base_zero"]
    sft_c = R["sft_facts_closed"]
    raft = R["raft_current"]
    raft_nm = R["raft_no_memo"]
    raft_st = R["raft_stale"]
    raft_cl = R["raft_closed"]
    inj = R["inject"]
    p1 = R["try_p1"]
    shuf = R["try_shuffle"]
    host = R["hosted"]
    ext = R.get("extractive_current", {})
    cloze = {row["name"]: row for row in R["cloze_mid"]}
    retr = {
        "current+memo": R["retrieval_current+memo"],
        "current-no-memo": R["retrieval_current-no-memo"],
        "stale+memo": R["retrieval_stale+memo"],
    }

    # 1. Closed-book vs RAG-zero vs RAFT on the main kinds.
    f, ax = fig(6.2, 4.0)
    labels = ["stable", "update", "tacit", "abstain"]
    def kinds(blob):
        return [_g(blob, f"{k}_acc") for k in labels]
    bar(ax, labels, [
        ("closed mid", kinds(closed_mid)),
        ("SFT facts, closed", kinds(sft_c)),
        ("RAFT", kinds(raft)),
        ("extractive ceiling", kinds(ext)),
    ], "accuracy", "Closed-book, RAFT and an extractive ceiling")
    p1path = save(f, 38, "closed-vs-rag-vs-raft")
    print(f"wrote {p1path}")

    # 2. Update test: new taper vs leftover five-day schedule.
    f, ax = fig(6.0, 3.8)
    ulabels = ["closed mid", "SFT facts", "RAFT\ncurrent", "RAFT\nstale index"]
    new_v = [_g(closed_mid, "update_acc"), _g(sft_c, "update_acc"),
             _g(raft, "update_acc"), _g(raft_st, "update_acc")]
    old_v = [_g(closed_mid, "update_old_hit"), _g(sft_c, "update_old_hit"),
             _g(raft, "update_old_hit"), _g(raft_st, "update_old_hit")]
    bar(ax, ulabels, [
        ("new 3-day taper", new_v),
        ("old 5-day taper", old_v),
    ], "rate", "The Leeds taper after the handbook was revised")
    p2 = save(f, 38, "update-taper")
    print(f"wrote {p2}")

    # 3. Tacit memo: closed, no-memo RAG, with-memo RAFT.
    f, ax = fig(6.0, 3.8)
    tlabels = ["closed mid", "SFT facts", "RAFT\nwithout memo", "RAFT\nwith memo"]
    tacc = [_g(closed_mid, "tacit_acc"), _g(sft_c, "tacit_acc"),
            _g(raft_nm, "tacit_acc"), _g(raft, "tacit_acc")]
    tabs = [_g(closed_mid, "tacit_abstain"), _g(sft_c, "tacit_abstain"),
            _g(raft_nm, "tacit_abstain"), _g(raft, "tacit_abstain")]
    bar(ax, tlabels, [
        ("tacit accuracy", tacc),
        ("tacit abstention", tabs),
    ], "rate", "Tacit facts stay at zero until they are in the index")
    p3 = save(f, 38, "tacit-memo")
    print(f"wrote {p3}")

    # 4. Citations and abstention.
    f, ax = fig(6.0, 3.8)
    clabels = ["RAFT", "RAFT P=1", "SFT facts\n+ RAG-zero", "RAG mid\nno SFT"]
    # p1 blob stores try_p1['p1'] as summarise() which has acc, cite, abstain
    p1s = p1.get("p1", {})
    sft_r = R.get("sft_facts_rag", {})
    bar(ax, clabels, [
        ("citation accuracy", [_g(raft, "cite"), _g(p1s, "cite"),
                               _g(sft_r, "cite"), _g(rag_mid, "cite")]),
        ("abstain-item accuracy", [_g(raft, "abstain_acc"),
                                   p1.get("p1_abstain_ok", 0),
                                   _g(sft_r, "abstain_acc"),
                                   _g(rag_mid, "abstain_acc")]),
    ], "rate", "Citations and abstention after RAFT")
    p4 = save(f, 38, "cite-abstain")
    print(f"wrote {p4}")

    # 5. Deliberate failure: no-distractor RAFT vs honest RAFT.
    f, ax = fig(6.0, 3.8)
    flabels = ["inverted-only\n(copy wrong)", "inverted-only\n(abstain)",
               "mixed pack\n(accuracy)"]
    bar(ax, flabels, [
        ("no-distractor RAFT", [
            inj["nodist_inverted_wrong"], 0.0,
            inj["nodist_mixed_acc"],
        ]),
        ("honest RAFT", [
            inj["raft_inverted_wrong"], inj["raft_inverted_abstain"],
            inj["raft_mixed_acc"],
        ]),
    ], "rate", "Training without distractors copies the leftover")
    p5 = save(f, 38, "inject-nodist")
    print(f"wrote {p5}")

    # 6. Domain SLM + RAG versus a general Wren.
    f, ax = fig(6.0, 3.8)
    dlabels = ["base\nclosed", "mid\nclosed", "base\n+ RAG-zero",
               "mid\n+ RAG-zero", "mid\n+ RAFT"]
    bar(ax, dlabels, [
        ("overall accuracy", [
            _g(closed_base, "acc"), _g(closed_mid, "acc"),
            _g(rag_base, "acc"), _g(rag_mid, "acc"), _g(raft, "acc"),
        ]),
    ], "accuracy", "A domain Wren plus RAFT, against a general Wren")
    p6 = save(f, 38, "domain-slm-rag")
    print(f"wrote {p6}")

    # 7. Hosted closed-book vs RAG.
    f, ax = fig(6.0, 3.8)
    hlabels = ["stable", "update", "tacit", "abstain"]
    bar(ax, hlabels, [
        ("Grok closed-book", [host["closed_stable"], host["closed_update"],
                              host["closed_tacit"], host["closed_abstain"]]),
        ("Grok + handbook", [host["rag_stable"], host["rag_update"],
                             host["rag_tacit"], host["rag_abstain"]]),
    ], "accuracy", "A hosted model, closed-book and with the handbook")
    p7 = save(f, 38, "hosted-closed-vs-rag")
    print(f"wrote {p7}")

    # 8. Retrieval recall.
    f, ax = fig(6.0, 3.8)
    rlabels = ["current\n+ memo", "current\nno memo", "stale\n+ memo"]
    bar(ax, rlabels, [
        ("recall@1", [retr[k]["recall@1"] for k in
                      ("current+memo", "current-no-memo", "stale+memo")]),
        ("tacit recall@1", [retr[k]["tacit@1"] for k in
                            ("current+memo", "current-no-memo", "stale+memo")]),
        ("update recall@1", [retr[k]["update@1"] for k in
                             ("current+memo", "current-no-memo", "stale+memo")]),
    ], "recall", "BM25 recall on the Juniper index")
    p8 = save(f, 38, "retrieval-recall")
    print(f"wrote {p8}")

    # 9. Shuffle try-it: random packs.
    f, ax = fig(5.8, 3.6)
    slabels = ["BM25 RAFT", "shuffled RAFT", "shuffled P=1"]
    bar(ax, slabels, [
        ("accuracy", [_g(raft, "acc"), shuf["raft"]["acc"], shuf["p1"]["acc"]]),
        ("abstention rate", [_g(raft, "abstain"), shuf["raft"]["abstain"],
                             shuf["p1"]["abstain"]]),
    ], "rate", "A shuffled retriever should raise abstention")
    p9 = save(f, 38, "shuffle-retriever")
    print(f"wrote {p9}")

    # 10. Cloze residual: what mid-training still holds in the weights.
    f, ax = fig(6.2, 3.8)
    clabels = ["JVP-RED", "robenacoxib", "old taper", "new taper",
               "tacit trocar", "tacit lactate"]
    cvals = [cloze[n]["ok"] for n in
             ("stable-red", "stable-robe", "old-taper", "new-taper",
              "tacit-trocar", "tacit-lactate")]
    bar(ax, clabels, [("mid-trained cloze", cvals)],
        "exact match", "What mid-training still holds in the weights")
    p10 = save(f, 38, "cloze-residual")
    print(f"wrote {p10}")

    # ---- scoreboard (re-read under lock for every write) ----
    rows = []

    def add(metric, value, unit, note):
        rows.append((38, metric, value, unit, note))

    add("wren_params", int(n_params()), "params",
        "byte-level Wren, mid-anneal checkpoint from chapter 37")
    add("ctx", CTX, "bytes", "stretched context so two short chunks fit")
    add("raft_steps", 400, "steps", "completion-only SFT length for RAFT and the facts baseline")
    add("extractive_acc", _g(ext, "acc"), "acc",
        "non-parametric reader: emit the target if BM25 packed the oracle, else ABSTAIN")
    add("extractive_tacit", _g(ext, "tacit_acc"), "acc",
        "extractive tacit accuracy when the memo is in the index")
    add("closed_mid_acc", closed_mid["acc"], "acc",
        "closed-book QA on mid-anneal, no SFT")
    add("closed_mid_stable", _g(closed_mid, "stable_acc"), "acc",
        "closed-book mid-anneal on stable house facts")
    add("closed_mid_update", _g(closed_mid, "update_acc"), "acc",
        "closed-book mid-anneal on the revised Leeds taper")
    add("closed_mid_tacit", _g(closed_mid, "tacit_acc"), "acc",
        "closed-book mid-anneal on unwritten tacit facts")
    add("sft_facts_closed_acc", sft_c["acc"], "acc",
        "closed-book SFT of the chapter-37 handbook, including the old taper")
    add("sft_facts_update", _g(sft_c, "update_acc"), "acc",
        "SFT-facts accuracy on the revised (3-day) taper")
    add("sft_facts_update_old", _g(sft_c, "update_old_hit"), "acc",
        "SFT-facts still emitting the five-day taper")
    add("sft_facts_tacit", _g(sft_c, "tacit_acc"), "acc",
        "SFT-facts closed-book on tacit probes")
    add("rag_mid_zero_acc", rag_mid["acc"], "acc",
        "mid-anneal with BM25 RAG, no RAG-specific SFT")
    add("rag_base_zero_acc", rag_base["acc"], "acc",
        "base Wren with BM25 RAG, no RAG-specific SFT")
    add("raft_acc", raft["acc"], "acc",
        "honest RAFT (P=0.8, distractors, abstention) on the current index")
    add("raft_cite", raft["cite"], "acc",
        "RAFT citation accuracy on the current index")
    add("raft_stable", _g(raft, "stable_acc"), "acc",
        "RAFT on stable house facts")
    add("raft_update", _g(raft, "update_acc"), "acc",
        "RAFT on the revised Leeds taper, current index")
    add("raft_update_old", _g(raft, "update_old_hit"), "acc",
        "RAFT emitting the stale five-day taper on the current index")
    add("raft_tacit", _g(raft, "tacit_acc"), "acc",
        "RAFT on tacit facts when the memo is in the index")
    add("raft_tacit_no_memo", _g(raft_nm, "tacit_acc"), "acc",
        "RAFT on tacit facts when the memo is withheld")
    add("raft_tacit_no_memo_abs", _g(raft_nm, "tacit_abstain"), "acc",
        "RAFT abstention on tacit facts when the memo is withheld")
    add("raft_abstain", _g(raft, "abstain_acc"), "acc",
        "RAFT abstention accuracy on unanswerable questions")
    add("raft_stale_update", _g(raft_st, "update_acc"), "acc",
        "RAFT on the taper when the index still holds the five-day leftover")
    add("raft_stale_old", _g(raft_st, "update_old_hit"), "acc",
        "RAFT emitting the five-day taper from a stale index")
    add("raft_closed_acc", raft_cl["acc"], "acc",
        "RAFT model asked closed-book, no documents")
    add("raft_closed_abs", raft_cl["abstain"], "acc",
        "RAFT model abstention rate when no documents are supplied")
    add("nodist_inverted_wrong", inj["nodist_inverted_wrong"], "acc",
        "no-distractor RAFT copying an inverted or stale leftover")
    add("raft_inverted_abstain", inj["raft_inverted_abstain"], "acc",
        "honest RAFT abstaining on inverted-only packs")
    add("raft_inverted_wrong", inj["raft_inverted_wrong"], "acc",
        "honest RAFT copying an inverted or stale leftover")
    add("p1_abstain", p1["p1_abstain_ok"], "acc",
        "always-oracle (P=1) RAFT on unanswerable questions")
    add("shuffle_raft_abs", shuf["raft"]["abstain"], "acc",
        "honest RAFT abstention under a shuffled retriever")
    add("shuffle_p1_abs", shuf["p1"]["abstain"], "acc",
        "P=1 RAFT abstention under a shuffled retriever")
    add("recall_at_1", retr["current+memo"]["recall@1"], "acc",
        "BM25 recall@1 on the current handbook plus memo")
    add("recall_tacit_no_memo", retr["current-no-memo"]["tacit@1"], "acc",
        "BM25 tacit recall@1 when the memo is withheld")
    add("cloze_old_taper", cloze["old-taper"]["ok"], "flag",
        "mid-anneal still completes the five-day Leeds taper")
    add("cloze_new_taper", cloze["new-taper"]["ok"], "flag",
        "mid-anneal completes the revised three-day Leeds taper")
    add("cloze_tacit", cloze["tacit-trocar"]["ok"], "flag",
        "mid-anneal completes the unwritten trocar habit")
    add("hosted_closed_acc", host["closed_acc"], "acc",
        "Grok zero-shot on Juniper questions, no documents")
    add("hosted_rag_acc", host["rag_acc"], "acc",
        "Grok with two BM25 handbook chunks")
    add("hosted_closed_update", host["closed_update"], "acc",
        "Grok closed-book on the revised Leeds taper")
    add("hosted_rag_update", host["rag_update"], "acc",
        "Grok with handbook chunks on the revised Leeds taper")
    add("hosted_cost_usd", host["cost_usd"], "USD",
        "hosted probe cost; 0 if every call was a cache hit or a local fallback")

    with open("/tmp/book2-score.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for chapter, metric, value, unit, note in rows:
            sb = Scoreboard()          # re-read just before each write
            sb.record(chapter, metric, value, unit, note)
    print(f"recorded {len(rows)} scoreboard rows")
    print("hosted cost $%.4f  closed %.3f  rag %.3f  raft acc %.3f  cite %.3f" %
          (host["cost_usd"], host["closed_acc"], host["rag_acc"],
           raft["acc"], raft["cite"]))


if __name__ == "__main__":
    main()
