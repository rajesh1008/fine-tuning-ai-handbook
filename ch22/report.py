"""Tables, figures and scoreboard rows for Chapter 22."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RES, results, ART
from kiln import plots
from kiln.scoreboard import Scoreboard
import numpy as np

R = results()


def V(key):
    return R[key]["value"]


def score_line(name, sc):
    if not sc:
        return f"{name}: (no score)"
    return (f"{name}: format {sc.get('format')}  all {sc.get('all')}  "
            f"stopped {sc.get('stopped')}  mean_new {sc.get('mean_new_tokens')}")


print("== package-lora ==")
lora = V("train-lora")
pkg = lora["package"]
print(f"trainable {lora['training']['trainable']}  frac {lora['training']['frac']}  "
      f"secs {lora['training']['secs']}  delta {pkg['delta_norm']:.4f}")
print(score_line("unmerged after train", lora["training"]["scores"]))
print(f"package bytes {pkg['total_bytes']}  tensors {pkg['n_tensors']}")
print(f"base fingerprint {lora['training']['base_fingerprint']}")
print(f"base revision {lora['training']['base_revision']}")
print(f"{'file':32s} {'bytes':>8s}  sha256")
for f in pkg["files"]:
    print(f"{f['name']:32s} {f['bytes']:8d}  {f['sha256']}")

print("== package-qlora ==")
qlora = V("train-qlora")
qpkg = qlora["package"]
print(f"trainable {qlora['training']['trainable']}  frac {qlora['training']['frac']}  "
      f"secs {qlora['training']['secs']}  delta {qpkg['delta_norm']:.4f}")
print(score_line("unmerged after train", qlora["training"]["scores"]))
print(f"package bytes {qpkg['total_bytes']}  tensors {qpkg['n_tensors']}")
print(f"{'file':32s} {'bytes':>8s}  sha256")
for f in qpkg["files"]:
    print(f"{f['name']:32s} {f['bytes']:8d}  {f['sha256']}")

print("== roundtrip ==")
rt = V("roundtrip")
print(f"repo {rt['repo_id']}  snapshot {rt['snapshot']}")
print(f"hash match {rt['hash_match']}  verify {rt['verify'] or 'ok'}  files {rt['n_files']}")
g = rt["unmerged_vs_merged"]
print(f"pulled unmerged vs merged max_abs {g['max_abs']:.3e}  argmax {g['argmax_agree']:.3f}")
print(score_line("pulled unmerged", rt["score_unmerged"]))
print(score_line("pulled merged", rt["score_merged"]))

print("== lora-parity ==")
lp = V("lora-parity")
print(f"inplace merge max_abs {lp['inplace']['max_abs']:.3e}  argmax {lp['inplace']['argmax_agree']:.3f}")
print(f"dense merge   max_abs {lp['dense']['max_abs']:.3e}  argmax {lp['dense']['argmax_agree']:.3f}")
print(score_line("unmerged", lp["score_unmerged"]))
print(score_line("dense merged", lp["score_merged"]))

print("== qlora-parity ==")
qp = V("qlora-parity")
print(f"dense merge   max_abs {qp['dense']['max_abs']:.3e}  argmax {qp['dense']['argmax_agree']:.3f}")
print(f"requant merge max_abs {qp['requant']['max_abs']:.3e}  argmax {qp['requant']['argmax_agree']:.3f}")
print(f"dense vs requant max_abs {qp['dense_vs_requant']['max_abs']:.3e}  "
      f"argmax {qp['dense_vs_requant']['argmax_agree']:.3f}")
print(score_line("unmerged", qp["score_unmerged"]))
print(score_line("dense merged", qp["score_dense"]))
print(score_line("requant merged", qp["score_requant"]))

print("== model-card ==")
card = V("model-card")
print(f"card bytes {card['bytes']}  sha256 {card['sha256']}")
print(f"package bytes after card {card['total_bytes']}  files {card['n_files']}  "
      f"verify {card['verify'] or 'ok'}")

print("== missing-template ==")
mt = V("missing-template")
print(f"verify issues: {mt['issues']}")
print(f"honest load: {mt['honest_load']}")
print(f"generate crash: {mt['generate_crash']}")
print(f"template file present {mt['has_template_file']}")
print(score_line("alpaca fallback", mt["score_fallback"]))

print("== wrong-revision ==")
wr = V("wrong-revision")
print(f"fingerprints equal {wr['fingerprints_equal']}")
print(f"verify issues: {wr['issues']}")
print(f"max_abs {wr['gap']['max_abs']:.3e}  argmax {wr['gap']['argmax_agree']:.3f}")
print(score_line("honest base", wr["score_honest"]))
print(score_line("noised base", wr["score_wrong"]))

print("== tamper ==")
tm = V("tamper")
print(f"hash changed {tm['hash_changed']}  issues {tm['issues']}")
print(f"honest {tm['honest'][:16]}  tampered {tm['tampered'][:16]}")

print("== refused-push ==")
rp = V("refused-push")
print(f"flag {rp['flag']!r}")
print(f"raised {rp['raised']}")

print("== honest-verify ==")
hv = V("honest-verify")
print(f"issues {hv['issues'] or 'ok'}  files {hv['n_files']}  bytes {hv['total_bytes']}")


# ----- figures -----
def _filesizes():
    f, ax = plots.fig(6.2, 3.6)
    files = pkg["files"]
    # After the card is written the file list may have grown; prefer model-card listing.
    names = [r["name"] for r in files]
    sizes = [r["bytes"] / 1024 for r in files]
    # Prefer the post-card listing when present.
    if "README.md" not in names and Path(ART / "juno-scribe-lora-r16" / "README.md").exists():
        from kiln.artefact import list_files
        rows, _ = list_files(ART / "juno-scribe-lora-r16")
        names = [r["name"] for r in rows]
        sizes = [r["bytes"] / 1024 for r in rows]
    order = np.argsort(sizes)[::-1]
    names = [names[i] for i in order]
    sizes = [sizes[i] for i in order]
    y = np.arange(len(names))
    ax.barh(y, sizes, color=plots.PALETTE[0], hatch=plots.HATCH[0], edgecolor="0.25", height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("KiB")
    ax.set_title("Scribe LoRA package, file sizes")
    plots.save(f, 22, "package_files")


def _parity():
    f, ax = plots.fig(6.2, 3.6)
    labels = ["LoRA inplace", "LoRA dense", "QLoRA dense", "QLoRA requant"]
    gaps = [
        lp["inplace"]["max_abs"],
        lp["dense"]["max_abs"],
        qp["dense"]["max_abs"],
        qp["requant"]["max_abs"],
    ]
    x = np.arange(len(labels))
    ax.bar(x, gaps, color=[plots.PALETTE[0], plots.PALETTE[0], plots.PALETTE[2], plots.PALETTE[1]],
           edgecolor="0.25", width=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("max abs logit difference")
    ax.set_yscale("log")
    ax.set_title("Merge parity on one Scribe probe")
    plots.save(f, 22, "parity_gaps")


def _scores():
    f, ax = plots.fig(6.2, 3.8)
    labels = ["LoRA unmerged", "LoRA merged", "QLoRA unmerged", "QLoRA dense",
              "QLoRA requant", "Missing template", "Wrong base"]
    fmt = [
        lp["score_unmerged"]["format"], lp["score_merged"]["format"],
        qp["score_unmerged"]["format"], qp["score_dense"]["format"],
        qp["score_requant"]["format"], mt["score_fallback"]["format"],
        wr["score_wrong"]["format"],
    ]
    stopped = [
        lp["score_unmerged"]["stopped"], lp["score_merged"]["stopped"],
        qp["score_unmerged"]["stopped"], qp["score_dense"]["stopped"],
        qp["score_requant"]["stopped"], mt["score_fallback"]["stopped"],
        wr["score_wrong"]["stopped"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w/2, fmt, w, label="format", color=plots.PALETTE[0], edgecolor="0.25")
    ax.bar(x + w/2, stopped, w, label="stop rate", color=plots.PALETTE[1], edgecolor="0.25", hatch=plots.HATCH[1])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7, rotation=20, ha="right")
    ax.set_ylabel("fraction")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.set_title("Format and stop rate after packaging, merge and injected failures")
    plots.save(f, 22, "ship_scores")


def _inject():
    f, ax = plots.fig(6.0, 3.6)
    labels = ["Honest LoRA", "Alpaca fallback", "Wrong base"]
    fmt = [lp["score_unmerged"]["format"], mt["score_fallback"]["format"], wr["score_wrong"]["format"]]
    stopped = [lp["score_unmerged"]["stopped"], mt["score_fallback"]["stopped"], wr["score_wrong"]["stopped"]]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w/2, fmt, w, label="format", color=plots.PALETTE[0], edgecolor="0.25")
    ax.bar(x + w/2, stopped, w, label="stop rate", color=plots.PALETTE[1], edgecolor="0.25", hatch=plots.HATCH[1])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("fraction")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.set_title("Injected packaging failures against the honest LoRA package")
    plots.save(f, 22, "inject")


def _sizes():
    f, ax = plots.fig(5.8, 3.5)
    # Adapter package vs a theoretical full fp32 dump of Pythia-14M.
    full = 14067712 * 4  # parameters * fp32 bytes, from earlier chapters
    labels = ["LoRA package", "QLoRA package", "Full fp32 dump"]
    vals = [V("model-card")["total_bytes"] / (1 << 20),
            qpkg["total_bytes"] / (1 << 20),
            full / (1 << 20)]
    x = np.arange(len(labels))
    colors = [plots.PALETTE[0], plots.PALETTE[2], plots.PALETTE[1]]
    ax.bar(x, vals, color=colors, edgecolor="0.25", width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("MiB")
    ax.set_title("Shipped artefact size, adapter package vs a full fp32 dump")
    plots.save(f, 22, "artefact_size")


_filesizes()
_parity()
_scores()
_inject()
_sizes()

sb = Scoreboard()
sb.record(22, "lora_package_bytes", V("model-card")["total_bytes"], "bytes",
          "Scribe LoRA r=16 package, including the model card")
sb.record(22, "lora_dense_merge_gap", lp["dense"]["max_abs"], "",
          "max abs logit difference, unmerged LoRA vs dense-merged")
sb.record(22, "qlora_dense_merge_gap", qp["dense"]["max_abs"], "",
          "max abs logit difference, unmerged QLoRA vs dequant+delta dense merge")
sb.record(22, "qlora_requant_merge_gap", qp["requant"]["max_abs"], "",
          "max abs logit difference, unmerged QLoRA vs merge-and-requantise")
sb.record(22, "roundtrip_hash_match", 1.0 if rt["hash_match"] else 0.0, "fraction",
          "adapter_model.safetensors SHA-256 after local-hub push and pull")
sb.record(22, "missing_template_caught", 1.0 if any("chat_template" in i for i in mt["issues"]) else 0.0,
          "fraction", "verify() reported missing chat_template.jinja")
sb.record(22, "wrong_base_gap", wr["gap"]["max_abs"], "",
          "max abs logit difference, honest base vs noised embed_in")
print("scoreboard updated")
print("== report-done ==")
