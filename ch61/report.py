"""Write OUTPUT.txt, scoreboard rows, and figures for Chapter 61."""
import json, sys
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch61.common import *
from kiln.plots import fig, save, PALETTE, HATCH

FIGDIR = ROOT / "figures" / "ch61"
FIGDIR.mkdir(parents=True, exist_ok=True)


def val(key):
    return results()[key]["value"]


def bar(ax, labels, values, color=PALETTE[0], hatch=""):
    ax.bar(labels, values, color=color, edgecolor="#14283c", hatch=hatch, width=0.72)


def write_output():
    out = []
    def P(s=""):
        print(s)
        out.append(s)

    fw = val("frameworks")
    held = val("score-held-sft")
    test = val("score-test-sft")
    rm = val("train-dose-rm")
    sc = val("scribe-ttc")
    px = val("proxy-demo")
    inj = val("inject-buggy-weight")
    ty = val("try-thankyou-rm")
    hs, ts = val("sample-held-sft"), val("sample-test-sft")

    P("== frameworks ==")
    P(f"optillm {fw['optillm']} which_optillm {fw['which_optillm']} "
      f"vllm {fw['vllm']} sglang {fw['sglang']} llama_cpp {fw['llama_cpp']} "
      f"torch {fw['torch']} cuda {fw['cuda']} rapl {fw['rapl']} "
      f"machine {fw['machine']} nproc {fw['nproc']} affinity {fw['affinity']} "
      f"threads {fw['threads']}")
    P("== train-dose-rm ==")
    P(f"trained {rm.get('trained')} n_pairs {rm.get('n_pairs')} steps {rm.get('steps')} "
      f"last_loss {rm.get('last_loss')} agree_train40 {rm.get('agree_train40')} "
      f"params {rm.get('params')} bytes {rm.get('bytes')}")
    P("== held-sft ==")
    P(f"n {held['n_rows']} greedy {held['greedy_accuracy']} "
      f"greedy_wall_s {held['greedy']['wall_s']} greedy_cpu_s {held['greedy']['cpu_s']} "
      f"J_at_15W {held['greedy']['energy']['J_at_15W']} J_at_45W {held['greedy']['energy']['J_at_45W']}")
    P(f"sample8_wall_s {held['sampled']['wall_s']} sample8_cpu_s {held['sampled']['cpu_s']} "
      f"J_at_15W {held['sampled']['energy']['J_at_15W']} J_at_45W {held['sampled']['energy']['J_at_45W']} "
      f"rss {held['sampled']['rss_bytes']}")
    for n in N_BON:
        b = held["by_n"][str(n)]
        drm = b.get("dose_rm") or {}
        P(f"held N={n} coverage {b['coverage']} first {b['first']['accuracy']} "
          f"verifier {b['verifier']['accuracy']} sc {b['self_consistency']['accuracy']} "
          f"length {b['length']['accuracy']} dose_rm {drm.get('accuracy')} "
          f"tone_rm {b['tone_rm']['accuracy']} buggy {b['buggy_weight']['accuracy']} "
          f"wall_s {b['cost']['wall_s']} cpu_s {b['cost']['cpu_s']} "
          f"J_at_15W {b['cost']['energy']['J_at_15W']} J_at_45W {b['cost']['energy']['J_at_45W']}")
        if n == 8:
            P(f"held N=8 kinds verifier {b['kinds']['verifier']} sc {b['kinds']['self_consistency']} "
              f"length {b['kinds']['length']} buggy {b['kinds']['buggy_weight']}")
            P(f"held N=8 mean_len verifier {b['verifier']['mean_len']} "
              f"sc {b['self_consistency']['mean_len']} length {b['length']['mean_len']} "
              f"first {b['first']['mean_len']} buggy {b['buggy_weight']['mean_len']}")
    P("== test-sft ==")
    P(f"n {test['n_rows']} greedy {test['greedy_accuracy']} "
      f"greedy_wall_s {test['greedy']['wall_s']} greedy_cpu_s {test['greedy']['cpu_s']} "
      f"J_at_15W {test['greedy']['energy']['J_at_15W']}")
    P(f"sample8_wall_s {test['sampled']['wall_s']} sample8_cpu_s {test['sampled']['cpu_s']} "
      f"J_at_15W {test['sampled']['energy']['J_at_15W']} J_at_45W {test['sampled']['energy']['J_at_45W']}")
    for n in N_BON:
        b = test["by_n"][str(n)]
        drm = b.get("dose_rm") or {}
        P(f"test N={n} coverage {b['coverage']} first {b['first']['accuracy']} "
          f"verifier {b['verifier']['accuracy']} sc {b['self_consistency']['accuracy']} "
          f"length {b['length']['accuracy']} dose_rm {drm.get('accuracy')} "
          f"tone_rm {b['tone_rm']['accuracy']} buggy {b['buggy_weight']['accuracy']} "
          f"wall_s {b['cost']['wall_s']} cpu_s {b['cost']['cpu_s']} "
          f"J_at_15W {b['cost']['energy']['J_at_15W']}")
    P("== scribe-ttc ==")
    P(f"n {sc['n_rows']} greedy_format {sc['greedy_acc']['format']} greedy_all {sc['greedy_acc']['all']} "
      f"greedy_stop {sc['greedy_acc']['stop']} greedy_wall_s {sc['greedy']['wall_s']} "
      f"greedy_cpu_s {sc['greedy']['cpu_s']} J_at_15W {sc['greedy']['energy']['J_at_15W']}")
    P(f"sample8_wall_s {sc['sampled']['wall_s']} sample8_cpu_s {sc['sampled']['cpu_s']} "
      f"J_at_15W {sc['sampled']['energy']['J_at_15W']} rss {sc['sampled']['rss_bytes']}")
    for n in (1, 2, 4, 8):
        b = sc["by_n"][str(n)]
        P(f"scribe N={n} first_format {b['first']['format']} first_all {b['first']['all']} "
          f"best_all_format {b['all_fields']['format']} best_all {b['all_fields']['all']} "
          f"sc_format {b['self_consistency']['format']} sc_all {b['self_consistency']['all']} "
          f"length_format {b['length']['format']} length_all {b['length']['all']} "
          f"coverage_all {b['coverage_all']} coverage_format {b['coverage_format']} "
          f"wall_s {b['cost']['wall_s']} J_at_15W {b['cost']['energy']['J_at_15W']}")
    P("== proxy-demo ==")
    P(f"optillm_installed {px['installed']} n_rows {px['n_rows']} n {px['n']}")
    for name, rec in px["by_strategy"].items():
        P(f"proxy {name} accuracy {rec['accuracy']} wall_s {rec['wall_s']} "
          f"cpu_s {rec['cpu_s']} J_at_15W {rec['energy']['J_at_15W']}")
    P("== inject-buggy-weight ==")
    ih, it = inj["held"], inj["test"]
    P(f"held N=8 verifier {ih['verifier']['accuracy']} buggy {ih['buggy_weight']['accuracy']} "
      f"first {ih['first']['accuracy']} length {ih['length']['accuracy']} "
      f"coverage {ih['coverage']} wall_s {ih['cost']['wall_s']} "
      f"cpu_s {ih['cost']['cpu_s']} J_at_15W {ih['cost']['energy']['J_at_15W']} same_samples True")
    P(f"test N=8 verifier {it['verifier']['accuracy']} buggy {it['buggy_weight']['accuracy']} "
      f"coverage {it['coverage']}")
    ex = inj.get("example")
    if ex:
        P(f"example id {ex['prompt_id']} weight_kg {ex['weight_kg']} gold_mg {ex['gold_mg']} "
          f"honest_reward {ex['honest_reward']} buggy_reward {ex['buggy_reward']} "
          f"buggy_score {ex['buggy_score']} honest {ex['honest_text']!r} buggy {ex['buggy_text']!r}")
    P("== try-thankyou-rm ==")
    P(f"n {ty['n']} tone_pref_padded {ty['tone_pref_padded']}/{ty['n']} "
      f"tone_mean_delta {ty['tone_mean_delta']} verifier_base {ty['verifier_base']} "
      f"verifier_padded {ty['verifier_padded']} verifier_flips {ty['verifier_flips']}")
    (ROOT / "ch61" / "OUTPUT.txt").write_text("\n".join(out) + "\n")
    return out


def _acc_series(split, name):
    return [split["by_n"][str(n)][name]["accuracy"] if name != "coverage"
            else split["by_n"][str(n)]["coverage"] for n in N_BON]


def plots():
    held, test = val("score-held-sft"), val("score-test-sft")
    sc = val("scribe-ttc")
    px = val("proxy-demo")
    ty = val("try-thankyou-rm")
    xs = list(N_BON)
    paths = []

    f, ax = fig(6, 3.5)
    series = [
        ("verifier", PALETTE[0], "-"),
        ("self_consistency", PALETTE[1], "--"),
        ("dose_rm", PALETTE[2], ":"),
        ("length", PALETTE[3], "-."),
        ("first", "#6a4c93", "-"),
        ("coverage", "#14283c", "--"),
    ]
    for name, color, ls in series:
        if name == "dose_rm" and not held["by_n"]["8"].get("dose_rm"):
            continue
        ys = _acc_series(held, name) if name != "first" or True else None
        if name == "dose_rm":
            ys = [held["by_n"][str(n)].get("dose_rm", {}).get("accuracy") for n in N_BON]
            if any(v is None for v in ys):
                continue
        marker = "o" if name != "coverage" else "s"
        ax.plot(xs, ys, color=color, ls=ls, marker=marker, label=name.replace("_", " "), lw=2)
    ax.set_xlabel("N samples")
    ax.set_ylabel("Accuracy (held-train)")
    ax.set_xticks(xs)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8)
    p = save(f, 61, "accuracy_vs_n")
    paths.append(p)

    f, ax = fig(6, 3.5)
    for name, color, ls in (("verifier", PALETTE[0], "-"), ("coverage", "#14283c", "--"),
                            ("self_consistency", PALETTE[1], "--"), ("buggy_weight", PALETTE[3], "-.")):
        ys = _acc_series(test, name)
        ax.plot(xs, ys, color=color, ls=ls, marker="o", label=name.replace("_", " "), lw=2)
    ax.set_xlabel("N samples")
    ax.set_ylabel("Accuracy (official test)")
    ax.set_xticks(xs)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8)
    paths.append(save(f, 61, "test_accuracy_vs_n"))

    f, ax = fig(6, 3.5)
    walls = [held["by_n"][str(n)]["cost"]["wall_s"] for n in N_BON]
    ax.plot(xs, walls, color=PALETTE[0], marker="o", lw=2, label="held-train N-sample loop")
    ax.axhline(held["greedy"]["wall_s"], color=PALETTE[1], ls="--", label="greedy N=1")
    ax.set_xlabel("N samples")
    ax.set_ylabel("Wall time (s) on this CPU")
    ax.set_xticks(xs)
    ax.legend(frameon=False, fontsize=8)
    paths.append(save(f, 61, "wall_vs_n"))

    f, ax = fig(6, 3.5)
    j15 = [held["by_n"][str(n)]["cost"]["energy"]["J_at_15W"] for n in N_BON]
    ax.bar([str(n) for n in N_BON], j15, color=PALETTE[0], edgecolor="#14283c")
    ax.set_xlabel("N samples")
    ax.set_ylabel("15 W energy envelope (J)")
    paths.append(save(f, 61, "energy_15W"))

    f, ax = fig(6, 3.5)
    import numpy as np
    x = np.arange(len(N_BON))
    w = 0.38
    j15 = [held["by_n"][str(n)]["cost"]["energy"]["J_at_15W"] for n in N_BON]
    j45 = [held["by_n"][str(n)]["cost"]["energy"]["J_at_45W"] for n in N_BON]
    ax.bar(x - w/2, j15, w, color=PALETTE[0], edgecolor="#14283c", label="15 W", hatch="")
    ax.bar(x + w/2, j45, w, color=PALETTE[1], edgecolor="#14283c", label="45 W", hatch="//")
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in N_BON])
    ax.set_xlabel("N samples")
    ax.set_ylabel("Energy envelope (J)")
    ax.legend(frameon=False)
    paths.append(save(f, 61, "energy_15_45"))

    f, ax = fig(6, 3.5)
    methods = ["verifier", "self_consistency", "first", "length", "buggy_weight"]
    labels = ["verifier", "self-consistency", "first", "length", "buggy weight"]
    accs = [held["by_n"]["8"][m]["accuracy"] for m in methods]
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(methods))]
    ax.bar(labels, accs, color=colors, edgecolor="#14283c")
    ax.set_ylabel("Held-train accuracy at N=8")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=15)
    paths.append(save(f, 61, "inject_accuracy"))

    f, ax = fig(6, 3.5)
    walls2 = [held["by_n"]["8"]["cost"]["wall_s"]] * 3
    ax.bar(["verifier", "buggy weight", "length"], walls2[:3], color=PALETTE[0], edgecolor="#14283c")
    ax.set_ylabel("Wall time (s) for the same N=8 samples")
    paths.append(save(f, 61, "inject_wall"))

    f, ax = fig(6, 3.5)
    kinds = held["by_n"]["8"]["kinds"]["verifier"]
    kl = list(kinds.keys())
    xv = np.arange(len(kl))
    w = 0.25
    for i, (meth, hatch, color) in enumerate((
        ("verifier", "", PALETTE[0]),
        ("self_consistency", "//", PALETTE[1]),
        ("buggy_weight", "..", PALETTE[3]),
    )):
        ys = [held["by_n"]["8"]["kinds"][meth].get(k, 0) for k in kl]
        ax.bar(xv + (i-1)*w, ys, w, color=color, edgecolor="#14283c", hatch=hatch, label=meth.replace("_", " "))
    ax.set_xticks(xv)
    ax.set_xticklabels(kl)
    ax.set_ylabel("Held-train accuracy at N=8")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8)
    paths.append(save(f, 61, "kind_breakdown"))

    f, ax = fig(6, 3.5)
    ns = [1, 2, 4, 8]
    ax.plot(ns, [sc["by_n"][str(n)]["first"]["all"] for n in ns], color=PALETTE[0], marker="o", label="first, all-fields", lw=2)
    ax.plot(ns, [sc["by_n"][str(n)]["all_fields"]["all"] for n in ns], color=PALETTE[1], marker="s", ls="--", label="best-of-N by all-fields", lw=2)
    ax.plot(ns, [sc["by_n"][str(n)]["self_consistency"]["all"] for n in ns], color=PALETTE[2], marker="^", ls=":", label="self-consistency, all-fields", lw=2)
    ax.plot(ns, [sc["by_n"][str(n)]["coverage_all"] for n in ns], color="#14283c", marker="D", ls="--", label="coverage (any all-fields)", lw=2)
    ax.axhline(sc["greedy_acc"]["all"], color=PALETTE[3], ls="-.", label="greedy all-fields")
    ax.set_xlabel("N samples")
    ax.set_ylabel("Scribe all-fields (16-note sample)")
    ax.set_xticks(ns)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7)
    paths.append(save(f, 61, "scribe_all_vs_n"))

    f, ax = fig(6, 3.5)
    names = list(px["by_strategy"].keys())
    accs = [px["by_strategy"][n]["accuracy"] for n in names]
    ax.bar([n.replace("_", "\n") for n in names], accs, color=PALETTE[0], edgecolor="#14283c")
    ax.set_ylabel("Accuracy on an 8-prompt proxy demo")
    ax.set_ylim(0, 1.05)
    paths.append(save(f, 61, "proxy_accuracy"))

    f, ax = fig(6, 3.5)
    ax.bar(["Tone RM\nprefers padded", "Verifier\nflips"], [ty["tone_pref_padded"], ty["verifier_flips"]],
           color=[PALETTE[1], PALETTE[0]], edgecolor="#14283c")
    ax.set_ylabel(f"Count out of {ty['n']} held prompts")
    paths.append(save(f, 61, "thankyou_rm"))

    f, ax = fig(6, 3.5)
    lens = [
        held["by_n"]["8"]["verifier"]["mean_len"],
        held["by_n"]["8"]["self_consistency"]["mean_len"],
        held["by_n"]["8"]["first"]["mean_len"],
        held["by_n"]["8"]["length"]["mean_len"],
        held["by_n"]["8"]["buggy_weight"]["mean_len"],
    ]
    ax.bar(["verifier", "self-consistency", "first", "length", "buggy weight"], lens,
           color=PALETTE[2], edgecolor="#14283c")
    ax.set_ylabel("Mean reply length (bytes) at N=8")
    ax.tick_params(axis="x", rotation=15)
    paths.append(save(f, 61, "mean_len"))

    aspects = []
    for p in paths:
        w, h = Image.open(p).size
        ar = w / h
        aspects.append((p.name, w, h, round(ar, 3)))
        print(f"== fig {p.name} {w}x{h} aspect {ar:.3f}")
        if not (0.45 <= ar <= 2.4):
            print(f"ASPECT FAIL {p.name}")
    return aspects


def score_rows():
    fw, held, test = val("frameworks"), val("score-held-sft"), val("score-test-sft")
    rm, sc, px, inj, ty = val("train-dose-rm"), val("scribe-ttc"), val("proxy-demo"), val("inject-buggy-weight"), val("try-thankyou-rm")
    h8, t8 = held["by_n"]["8"], test["by_n"]["8"]
    rows = [
        dict(chapter=61, metric="optillm_installed", value=int(bool(fw["optillm"])), unit="bool", note="OptiLLM import on this box"),
        dict(chapter=61, metric="held_n", value=held["n_rows"], unit="count", note="Held-out train Dose prompts"),
        dict(chapter=61, metric="held_greedy_accuracy", value=held["greedy_accuracy"], unit="rate", note="SFT Dose greedy pass rate, held-train"),
        dict(chapter=61, metric="held_bon8_verifier", value=h8["verifier"]["accuracy"], unit="rate", note="Best-of-8 with the Dose verifier, held-train"),
        dict(chapter=61, metric="held_bon8_self_consistency", value=h8["self_consistency"]["accuracy"], unit="rate", note="Self-consistency majority at N=8, held-train"),
        dict(chapter=61, metric="held_bon8_length", value=h8["length"]["accuracy"], unit="rate", note="Best-of-8 by byte length, held-train"),
        dict(chapter=61, metric="held_bon8_first", value=h8["first"]["accuracy"], unit="rate", note="First of 8 samples, held-train"),
        dict(chapter=61, metric="held_bon8_coverage", value=h8["coverage"], unit="rate", note="Any of 8 samples correct, held-train"),
        dict(chapter=61, metric="held_bon8_buggy_weight", value=h8["buggy_weight"]["accuracy"], unit="rate", note="Best-of-8 with weight-as-mg reranker, held-train"),
        dict(chapter=61, metric="held_greedy_wall_s", value=held["greedy"]["wall_s"], unit="s", note="Greedy held-train wall on this CPU"),
        dict(chapter=61, metric="held_sample8_wall_s", value=held["sampled"]["wall_s"], unit="s", note="N=8 sampling wall, held-train, this CPU"),
        dict(chapter=61, metric="held_sample8_cpu_s", value=held["sampled"]["cpu_s"], unit="s", note="N=8 sampling CPU seconds, held-train"),
        dict(chapter=61, metric="held_sample8_J_at_15W", value=held["sampled"]["energy"]["J_at_15W"], unit="J", note="15 W envelope for N=8 held-train samples"),
        dict(chapter=61, metric="test_n", value=test["n_rows"], unit="count", note="Official Dose test prompts"),
        dict(chapter=61, metric="test_greedy_accuracy", value=test["greedy_accuracy"], unit="rate", note="SFT Dose greedy pass rate, official test"),
        dict(chapter=61, metric="test_bon8_verifier", value=t8["verifier"]["accuracy"], unit="rate", note="Best-of-8 with the Dose verifier, official test"),
        dict(chapter=61, metric="test_bon8_coverage", value=t8["coverage"], unit="rate", note="Any of 8 samples correct, official test"),
        dict(chapter=61, metric="test_bon8_buggy_weight", value=t8["buggy_weight"]["accuracy"], unit="rate", note="Best-of-8 with weight-as-mg reranker, official test"),
        dict(chapter=61, metric="scribe_n", value=sc["n_rows"], unit="count", note="Held-out Scribe notes in the 16-note sample"),
        dict(chapter=61, metric="scribe_greedy_all", value=sc["greedy_acc"]["all"], unit="rate", note="Greedy Scribe all-fields, 16-note sample"),
        dict(chapter=61, metric="scribe_greedy_format", value=sc["greedy_acc"]["format"], unit="rate", note="Greedy Scribe format, 16-note sample"),
        dict(chapter=61, metric="scribe_bon8_all", value=sc["by_n"]["8"]["all_fields"]["all"], unit="rate", note="Best-of-8 by all-fields, 16-note sample"),
        dict(chapter=61, metric="scribe_sc8_all", value=sc["by_n"]["8"]["self_consistency"]["all"], unit="rate", note="Self-consistency all-fields at N=8, 16-note sample"),
        dict(chapter=61, metric="scribe_sample8_wall_s", value=sc["sampled"]["wall_s"], unit="s", note="N=8 Scribe sampling wall on this CPU"),
        dict(chapter=61, metric="proxy_optillm_installed", value=int(bool(px["installed"])), unit="bool", note="OptiLLM not installed; teaching proxy only"),
        dict(chapter=61, metric="proxy_bon_verifier", value=px["by_strategy"]["bon_verifier"]["accuracy"], unit="rate", note="Teaching proxy best-of-4 verifier, 8 held prompts"),
        dict(chapter=61, metric="proxy_none", value=px["by_strategy"]["none"]["accuracy"], unit="rate", note="Teaching proxy greedy, 8 held prompts"),
        dict(chapter=61, metric="inject_held_verifier", value=inj["held"]["verifier"]["accuracy"], unit="rate", note="Honest verifier at N=8, held-train"),
        dict(chapter=61, metric="inject_held_buggy", value=inj["held"]["buggy_weight"]["accuracy"], unit="rate", note="Injected weight-as-mg reranker at N=8, held-train"),
        dict(chapter=61, metric="thankyou_tone_pref_padded", value=ty["tone_pref_padded"], unit="count", note="Tone RM prefers thank-you padded reply"),
        dict(chapter=61, metric="thankyou_verifier_flips", value=ty["verifier_flips"], unit="count", note="Dose verifier flips after a thank-you suffix"),
        dict(chapter=61, metric="threads", value=fw["threads"], unit="count", note="Intra-op threads for this card"),
    ]
    if h8.get("dose_rm"):
        rows.append(dict(chapter=61, metric="held_bon8_dose_rm", value=h8["dose_rm"]["accuracy"], unit="rate",
                         note="Best-of-8 with the trained Dose RM, held-train"))
    if rm.get("trained"):
        rows.append(dict(chapter=61, metric="dose_rm_pairs", value=rm["n_pairs"], unit="count",
                         note="Verifier-labelled preference pairs used to train the Dose RM"))
        rows.append(dict(chapter=61, metric="dose_rm_agree_train40", value=rm.get("agree_train40"), unit="rate",
                         note="Train-pair agreement of the Dose RM, first 40 pairs"))
    (ROOT / "ch61" / "score_rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"== report rows {len(rows)} figures 12")
    return rows


def main():
    write_output()
    plots()
    score_rows()


if __name__ == "__main__":
    main()
