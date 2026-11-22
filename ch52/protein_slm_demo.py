"""Tiny antibody-motif and toy-CIF generators on the same character-level body."""
from __future__ import annotations

import re
from pathlib import Path

import torch

from common import (
    ART, CTX, SEED, Vocab, cached, generate, make_model, save_model, seed_all, train_sft,
)

AA = "ACDEFGHIKLMNPQRSTVWY"
N_PROT = 32
LEN = 12

# Juniper-flavoured epitope prompts. Each one names a motif a later
# judge can check from the letters alone. These are teaching motifs,
# not real epitopes.
PROTEIN = [
    dict(name="parvo", prompt="EPITOPE parvo\n", motif="CxxC", start="QV",
         pattern=re.compile(r"^QV.*C..C")),
    dict(name="calici", prompt="EPITOPE calici\n", motif="GGG", start="EV",
         pattern=re.compile(r"^EV.{5}GGG")),
    dict(name="lepto", prompt="EPITOPE lepto\n", motif="KxK", start="DI",
         pattern=re.compile(r"^DI.*K.K")),
]


def _fill(start, motif_fn, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(40):
        rest = "".join(
            AA[int(torch.randint(0, 20, (1,), generator=g).item())]
            for _ in range(LEN - len(start))
        )
        seq = start + rest
        seq = motif_fn(seq)
        if len(seq) == LEN:
            out.append(seq)
    # unique, first 16
    seen, keep = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            keep.append(s)
        if len(keep) == 16:
            break
    return keep


def parvo_seq(s):
    # positions 6 and 9 (1-based 7 and 10) are C, already starts QV
    body = list(s)
    body[0], body[1] = "Q", "V"
    body[6], body[9] = "C", "C"
    return "".join(body)


def calici_seq(s):
    body = list(s)
    body[0], body[1] = "E", "V"
    body[7], body[8], body[9] = "G", "G", "G"
    return "".join(body)


def lepto_seq(s):
    body = list(s)
    body[0], body[1] = "D", "I"
    body[8], body[10] = "K", "K"
    return "".join(body)


def protein_gold():
    return (
        [dict(name="parvo", prompt="EPITOPE parvo\n", seq=s)
         for s in _fill("QV", parvo_seq, 101)]
        + [dict(name="calici", prompt="EPITOPE calici\n", seq=s)
           for s in _fill("EV", calici_seq, 202)]
        + [dict(name="lepto", prompt="EPITOPE lepto\n", seq=s)
           for s in _fill("DI", lepto_seq, 303)]
    )


def motif_ok(name, seq):
    rec = {p["name"]: p for p in PROTEIN}[name]
    if len(seq) != LEN or any(c not in AA for c in seq):
        return False
    return rec["pattern"].search(seq) is not None


# [listing: motif-judge]
def grade_protein(seqs_by_prompt):
    rows = []
    for name, seqs in seqs_by_prompt.items():
        hits = [int(motif_ok(name, s)) for s in seqs]
        uniq = len(set(seqs)) / max(len(seqs), 1)
        valid = [int(len(s) == LEN and all(c in AA for c in s)) for s in seqs]
        rows.append(dict(
            name=name, n=len(seqs), motif=round(sum(hits) / len(seqs), 4),
            unique=round(uniq, 4), valid=round(sum(valid) / len(seqs), 4),
        ))
    motif = round(sum(r["motif"] for r in rows) / len(rows), 4)
    return dict(motif=motif, unique=round(sum(r["unique"] for r in rows) / len(rows), 4),
                valid=round(sum(r["valid"] for r in rows) / len(rows), 4), rows=rows)
# [/listing]


def sample_proteins(model, vocab, n=N_PROT, seed=SEED):
    out = {}
    for i, rec in enumerate(PROTEIN):
        seqs = []
        for j in range(n):
            g = torch.Generator().manual_seed(seed + 50 * i + j)
            comp = generate(model, vocab, rec["prompt"], max_new=LEN + 2,
                            temperature=0.8, top_k=20, gen=g)
            seq = "".join(c for c in comp.strip().split("\n")[0] if c in AA)[:LEN]
            seqs.append(seq)
        out[rec["name"]] = seqs
    return out


# --- toy CIF ---

CIF_PROMPTS = [
    dict(name="cubic_c", prompt="CIF cubic 5.00 C\n", system="cubic", a=5.00, b=5.00, c=5.00, atom="C"),
    dict(name="cubic_si", prompt="CIF cubic 4.00 Si\n", system="cubic", a=4.00, b=4.00, c=4.00, atom="Si"),
    dict(name="tetra_n", prompt="CIF tetra 4.00 6.00 N\n", system="tetra", a=4.00, b=4.00, c=6.00, atom="N"),
]


def gold_cif(rec):
    """A compact teaching dialect of the CIF fields used in this lab.

    Production generators emit full IUCr CIF. The official model is a
    64-wide character transformer; the short tags keep the same lattice,
    group, and site fields inside a file it can close on this CPU.
    """
    a, b, c, atom = rec["a"], rec["b"], rec["c"], rec["atom"]
    return (
        f"data_{rec['name']}\n"
        f"_a {a:.2f}\n"
        f"_b {b:.2f}\n"
        f"_c {c:.2f}\n"
        f"_alpha 90.00\n"
        f"_beta 90.00\n"
        f"_gamma 90.00\n"
        f"_group P1\n"
        f"_atom {atom} 0.00 0.00 0.00\n"
    )


def _num(text, key):
    m = re.search(rf"{re.escape(key)}\s+([0-9]+(?:\.[0-9]+)?)", text)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def parse_cif(text):
    a, b, c = _num(text, "_a"), _num(text, "_b"), _num(text, "_c")
    al, be, ga = _num(text, "_alpha"), _num(text, "_beta"), _num(text, "_gamma")
    am = re.search(r"_atom\s+([A-Za-z]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", text)
    if am:
        atom = am.group(1)
        xs = [float(am.group(i)) for i in (2, 3, 4)]
    else:
        atom, xs = None, [None, None, None]
    return dict(a=a, b=b, c=c, alpha=al, beta=be, gamma=ga, atom=atom, xyz=xs)


def cif_valid(text, rec):
    p = parse_cif(text)
    if any(v is None for v in (p["a"], p["b"], p["c"], p["alpha"], p["beta"], p["gamma"], p["atom"])):
        return False
    if any(v is None for v in p["xyz"]):
        return False
    if not (2.0 <= p["a"] <= 10.0 and 2.0 <= p["b"] <= 10.0 and 2.0 <= p["c"] <= 10.0):
        return False
    if abs(p["alpha"] - 90) > 0.5 or abs(p["beta"] - 90) > 0.5 or abs(p["gamma"] - 90) > 0.5:
        return False
    if not all(0.0 <= x < 1.0 for x in p["xyz"]):
        return False
    if rec["system"] == "cubic":
        if abs(p["a"] - p["b"]) > 0.05 or abs(p["a"] - p["c"]) > 0.05:
            return False
        if abs(p["a"] - rec["a"]) > 0.15:
            return False
    else:
        if abs(p["a"] - rec["a"]) > 0.15 or abs(p["c"] - rec["c"]) > 0.15:
            return False
    return p["atom"].lower() == rec["atom"].lower()


def build_science_vocab():
    golds = protein_gold()
    texts = [g["prompt"] + g["seq"] + "\n" for g in golds]
    texts += [r["prompt"] + gold_cif(r) for r in CIF_PROMPTS] * 16
    chars = AA + "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n_.'-"
    for t in texts:
        for ch in t:
            if ch not in chars:
                chars += ch
    return Vocab(chars), texts, golds


def main():
    vocab, texts, golds = build_science_vocab()

    def recipe(log):
        m = make_model(vocab, seed=SEED + 3)
        log(f"science_recipe seed {SEED+3}  params {m.n_params()}  vocab {len(vocab)}  "
            f"n_protein_gold {len(golds)}  n_cif {len(CIF_PROMPTS)}  len {LEN}  n_sample {N_PROT}")
        return dict(params=m.n_params(), vocab=len(vocab), n_protein_gold=len(golds), n_cif=len(CIF_PROMPTS))

    cached("science_recipe", recipe)

    def train(log):
        model = make_model(vocab, seed=SEED + 3)
        stats = train_sft(model, vocab, texts, steps=250, lr=3e-3, batch=8,
                          seed=SEED + 3, log=log, tag="science")
        path = ART / "science.pt"
        save_model(model, path)
        log(f"science saved {path}  best_loss {stats['best_loss']}  last_loss {stats['last_loss']}  "
            f"steps {stats['steps']}  wall_s {stats['wall_s']}  params {model.n_params()}")
        model.eval()
        # untrained baseline
        base = make_model(vocab, seed=SEED + 9)
        base.eval()
        base_seqs = sample_proteins(base, vocab, n=N_PROT, seed=SEED + 9)
        base_grade = grade_protein(base_seqs)
        log(f"protein_base  motif {base_grade['motif']}  unique {base_grade['unique']}  valid {base_grade['valid']}")
        for r in base_grade["rows"]:
            log(f"  base_{r['name']}  motif {r['motif']}  unique {r['unique']}  valid {r['valid']}")
        seqs = sample_proteins(model, vocab, n=N_PROT, seed=SEED + 4)
        grade = grade_protein(seqs)
        log(f"protein_sft  motif {grade['motif']}  unique {grade['unique']}  valid {grade['valid']}")
        for r in grade["rows"]:
            log(f"  sft_{r['name']}  motif {r['motif']}  unique {r['unique']}  valid {r['valid']}  eg {seqs[r['name']][0]}")
        # CIF
        cif_hits = []
        cif_parse = []
        examples = {}
        for rec in CIF_PROMPTS:
            ok = 0
            parsed = 0
            eg = None
            for j in range(N_PROT):
                g = torch.Generator().manual_seed(SEED + 80 + 20 * CIF_PROMPTS.index(rec) + j)
                comp = generate(model, vocab, rec["prompt"], max_new=120, temperature=0.2, top_k=8, gen=g)
                text = rec["prompt"] + comp
                if parse_cif(text)["a"] is not None:
                    parsed += 1
                if cif_valid(text, rec):
                    ok += 1
                    if eg is None:
                        eg = comp.strip().replace("\n", " | ")[:80]
            hit = round(ok / N_PROT, 4)
            pr = round(parsed / N_PROT, 4)
            cif_hits.append(hit)
            cif_parse.append(pr)
            examples[rec["name"]] = eg or ""
            log(f"cif_{rec['name']}  valid {hit}  parsed {pr}  n {N_PROT}  eg {examples[rec['name']]}")
        cif_mean = round(sum(cif_hits) / len(cif_hits), 4)
        parse_mean = round(sum(cif_parse) / len(cif_parse), 4)
        log(f"cif_mean  valid {cif_mean}  parsed {parse_mean}")
        stats.update(
            path=str(path),
            protein_base=base_grade, protein_sft=grade,
            cif_valid=cif_mean, cif_parsed=parse_mean,
            cif_rows={r["name"]: dict(valid=cif_hits[i], parsed=cif_parse[i])
                      for i, r in enumerate(CIF_PROMPTS)},
        )
        return stats

    cached("science", train)
    print("science lab complete")


if __name__ == "__main__":
    main()
