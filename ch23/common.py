"""Shared helpers for the Chapter 23 lab: encoder and seq2seq fine-tuning on Juniper notes, CPU only."""
import gc, hashlib, json, os, random, re, sys, time, urllib.request, warnings
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Models are fetched once by the lab README; subsequent runs stay offline.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
import transformers
transformers.logging.set_verbosity_error()
from transformers import (BertConfig, BertForQuestionAnswering,
                          BertForSequenceClassification, BertForTokenClassification,
                          BertTokenizerFast)
from kiln import ROOT, hosted

sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(1)

CH = ROOT / "ch23"
RES = CH / "results.json"
ART = CH / "artifacts"
CACHE = CH / "cache"
DATA = ROOT / "data" / "juniper_notes_v1"
ART.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

BERT = "prajjwal1/bert-tiny"
T5 = "google-t5/t5-small"
T5_FALLBACK = "google/t5-efficient-tiny"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"



def bert_config(**kw):
    cfg = BertConfig.from_pretrained(BERT)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def bert_clf(num_labels=3):
    return BertForSequenceClassification.from_pretrained(BERT, config=bert_config(num_labels=num_labels))


def bert_ner(num_labels):
    return BertForTokenClassification.from_pretrained(BERT, config=bert_config(num_labels=num_labels))


def bert_qa():
    return BertForQuestionAnswering.from_pretrained(BERT, config=bert_config())


def bert_ranker():
    return BertForSequenceClassification.from_pretrained(BERT, config=bert_config(num_labels=1))


def bert_tok():
    """bert-tiny ships only vocab.txt; the fast WordPiece class still loads it."""
    return BertTokenizerFast.from_pretrained(BERT)


LABELS = ["routine", "urgent", "emergency"]
LAB2ID = {l: i for i, l in enumerate(LABELS)}
ENTITY_TYPES = ["AGE", "SPECIES", "DRUG", "VITAL", "COMPLAINT"]
BIO = ["O"] + [f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")]
BIO2ID = {t: i for i, t in enumerate(BIO)}
ID2BIO = {i: t for t, i in BIO2ID.items()}

DRUGS = sorted([
    "amoxicillin-clavulanate", "buprenorphine", "trazodone", "omeprazole",
    "meloxicam", "cefovecin", "robenacoxib", "maropitant", "carprofen",
    "gabapentin", "ibuprofen",
], key=len, reverse=True)

COMPLAINTS = sorted([
    "limping on the left hind", "collapsed in the garden", "booster vaccination due",
    "drinking more than usual", "straining to urinate", "seizure this morning",
    "ate a packet of ibuprofen", "laboured breathing", "bloated abdomen",
    "small cut on paw", "pale gums", "itchy ears", "not eating", "no vomiting",
    "weight check", "diarrhoea",
], key=len, reverse=True)

AGE_RE = re.compile(r"\b\d+yo\b", re.I)
SPECIES_RE = re.compile(r"\b(dog|cat|rabbit)\b", re.I)
DRUG_RE = re.compile(r"\b(" + "|".join(re.escape(d) for d in DRUGS) + r")\b", re.I)
VITAL_RE = re.compile(r"\b(?:temp\s+\d+(?:\.\d+)?C|RR\s+\d+/min|CRT\s*>\s*2s|HR\s+normal)\b", re.I)
COMPLAINT_RE = re.compile(r"(?:" + "|".join(re.escape(c) for c in COMPLAINTS) + r")", re.I)

EMERG_KW = ["collapsed", "seizure", "laboured breathing", "pale gums", "crt >",
            "ate a packet", "rr 60"]
URGENT_KW = ["diarrhoea", "bloated", "straining", "not eating", "limping",
             "currently on", "temp 39.9", "itchy ears", "drinking more"]


def results():
    return json.loads(RES.read_text()) if RES.exists() else {}


def cached(key, fn):
    r = results()
    if key in r:
        for l in r[key]["log"]:
            print(l)
        return r[key]["value"]
    lines = []
    def log(s):
        print(s)
        lines.append(s)
    v = fn(log)
    r = results()
    r[key] = {"log": lines, "value": _py(v)}
    RES.write_text(json.dumps(r, indent=1))
    return v


def _py(o):
    if isinstance(o, dict):
        return {k: _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return o


def release(*objs):
    for o in objs:
        del o
    gc.collect()


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_jsonl(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_encoder(split):
    return load_jsonl(DATA / f"encoder_{split}.jsonl")


def load_retrieval(split):
    return load_jsonl(DATA / f"retrieval_{split}.jsonl")


def find_spans(text, regex, typ):
    return [{"type": typ, "start": m.start(), "end": m.end(), "text": text[m.start():m.end()]}
            for m in regex.finditer(text)]


def extract(text):
    spans = []
    spans += find_spans(text, AGE_RE, "AGE")
    spans += find_spans(text, SPECIES_RE, "SPECIES")
    spans += find_spans(text, DRUG_RE, "DRUG")
    spans += find_spans(text, VITAL_RE, "VITAL")
    spans += find_spans(text, COMPLAINT_RE, "COMPLAINT")
    spans.sort(key=lambda s: (s["start"], -(s["end"] - s["start"])))
    kept, occupied = [], [False] * len(text)
    for s in spans:
        if any(occupied[s["start"]:s["end"]]):
            continue
        for i in range(s["start"], s["end"]):
            occupied[i] = True
        kept.append(s)
    return kept


def fields(text):
    spans = extract(text)
    by = defaultdict(list)
    for s in spans:
        by[s["type"]].append(s["text"])
    return {
        "age": by["AGE"][0] if by["AGE"] else None,
        "species": by["SPECIES"][0].lower() if by["SPECIES"] else None,
        "drugs": [t.lower() for t in by["DRUG"]],
        "vitals": by["VITAL"],
        "complaints": by["COMPLAINT"],
        "spans": spans,
    }


def gold_summary(text, label):
    f = fields(text)
    bits = []
    if f["age"] and f["species"]:
        bits.append(f"{f['age']} {f['species']}")
    elif f["species"]:
        bits.append(f["species"])
    bits.extend(f["complaints"])
    bits.extend(f["vitals"])
    body = ", ".join(bits) if bits else text.split(".")[0][:80]
    return f"{body}. Triage: {label}."


def keyword_label(text):
    t = text.lower()
    if any(k in t for k in EMERG_KW):
        return "emergency"
    if any(k in t for k in URGENT_KW):
        return "urgent"
    return "routine"


def stratified(rows, n, seed=0, key="label"):
    by = defaultdict(list)
    for r in rows:
        by[r[key]].append(r)
    rng = random.Random(seed)
    for v in by.values():
        rng.shuffle(v)
    if n >= len(rows):
        out = list(rows)
        rng.shuffle(out)
        return out
    labels = sorted(by)
    # proportional, at least one of each class when n allows
    quotas = {}
    remaining = n
    for i, lab in enumerate(labels):
        left = len(labels) - i
        q = max(1, remaining // left) if remaining else 0
        q = min(q, len(by[lab]), remaining)
        quotas[lab] = q
        remaining -= q
    # leftovers to the largest classes
    order = sorted(labels, key=lambda l: -len(by[l]))
    i = 0
    while remaining > 0:
        lab = order[i % len(order)]
        if quotas[lab] < len(by[lab]):
            quotas[lab] += 1
            remaining -= 1
        i += 1
        if i > n * len(labels) + 8:
            break
    out = []
    for lab in labels:
        out.extend(by[lab][:quotas[lab]])
    rng.shuffle(out)
    return out[:n]


def metrics_clf(y_true, y_pred, labels=LABELS):
    from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
    acc = float(accuracy_score(y_true, y_pred))
    macro = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    rec = {lab: float(recall_score(y_true, y_pred, labels=[lab], average="micro", zero_division=0))
           for lab in labels}
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {"n": len(y_true), "accuracy": round(acc, 4), "macro_f1": round(macro, 4),
            "recall": {k: round(v, 4) for k, v in rec.items()}, "cm": cm}


def char_tags(text, spans):
    tags = ["O"] * len(text)
    for s in spans:
        typ = s["type"]
        if s["start"] >= len(text):
            continue
        tags[s["start"]] = f"B-{typ}"
        for i in range(s["start"] + 1, min(s["end"], len(text))):
            tags[i] = f"I-{typ}"
    return tags


def align_correct(text, spans, tok, max_len=128):
    # [listing: align]
    enc = tok(text, return_offsets_mapping=True, truncation=True,
              max_length=max_len, add_special_tokens=True)
    tags = char_tags(text, spans)
    labels = []
    for (start, end) in enc["offset_mapping"]:
        if end <= start:
            labels.append(-100)
        else:
            labels.append(BIO2ID[tags[start]])
    # [/listing]
    return enc, labels


def align_broken(text, spans, tok, max_len=128):
    """Injected failure: zip whitespace-word labels onto WordPiece ids, including [CLS]."""
    # [listing: misalign]
    enc = tok(text, return_offsets_mapping=True, truncation=True,
              max_length=max_len, add_special_tokens=True)
    word_labels = []
    for word in text.split():
        typ = None
        for s in spans:
            if word.lower() in s["text"].lower() or s["text"].lower() in word.lower():
                typ = s["type"]
                break
        word_labels.append(BIO2ID[f"B-{typ}"] if typ else BIO2ID["O"])
    labels = []
    for i in range(len(enc["input_ids"])):
        labels.append(word_labels[i] if i < len(word_labels) else BIO2ID["O"])
    # [/listing]
    return enc, labels


def decode_entities(text, offsets, pred_ids):
    ents, cur = [], None
    for pid, (start, end) in zip(pred_ids, offsets):
        if end <= start or pid < 0:
            if cur:
                ents.append(cur); cur = None
            continue
        tag = ID2BIO.get(int(pid), "O")
        if tag == "O":
            if cur:
                ents.append(cur); cur = None
            continue
        pre, typ = tag.split("-", 1)
        if pre == "B" or cur is None or cur["type"] != typ:
            if cur:
                ents.append(cur)
            cur = {"type": typ, "start": start, "end": end, "text": text[start:end]}
        else:
            cur["end"] = end
            cur["text"] = text[cur["start"]:end]
    if cur:
        ents.append(cur)
    return ents


def entity_f1(gold_list, pred_list):
    """Exact span-and-type entity F1, plus per-type F1."""
    def keys(ents):
        return Counter((e["type"], e["start"], e["end"]) for e in ents)
    tp = fp = fn = 0
    per = {t: {"tp": 0, "fp": 0, "fn": 0} for t in ENTITY_TYPES}
    for g, p in zip(gold_list, pred_list):
        gs, ps = keys(g), keys(p)
        for k, c in gs.items():
            hit = min(c, ps.get(k, 0))
            miss = c - hit
            tp += hit; fn += miss
            per[k[0]]["tp"] += hit; per[k[0]]["fn"] += miss
        for k, c in ps.items():
            extra = c - min(c, gs.get(k, 0))
            fp += extra
            per[k[0]]["fp"] += extra
    def pack(tp, fp, fn):
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return {"precision": round(prec, 4), "recall": round(rec, 4),
                "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}
    out = pack(tp, fp, fn)
    out["per_type"] = {t: pack(**per[t]) for t in ENTITY_TYPES}
    return out


def rouge_scores(preds, refs):
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    acc = {k: {"p": 0.0, "r": 0.0, "f": 0.0} for k in ("rouge1", "rouge2", "rougeL")}
    n = max(len(preds), 1)
    for p, r in zip(preds, refs):
        s = scorer.score(r, p)
        for k in acc:
            acc[k]["p"] += s[k].precision
            acc[k]["r"] += s[k].recall
            acc[k]["f"] += s[k].fmeasure
    return {k: {"precision": round(v["p"] / n, 4), "recall": round(v["r"] / n, 4),
                "f": round(v["f"] / n, 4)} for k, v in acc.items()}


def normalize_qa(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s\.\-/]+", " ", s)
    return " ".join(s.split())


def qa_em_f1(pred, gold):
    p, g = normalize_qa(pred), normalize_qa(gold)
    em = int(p == g)
    pt, gt = p.split(), g.split()
    if not pt and not gt:
        return em, 1.0
    if not pt or not gt:
        return em, 0.0
    common = Counter(pt) & Counter(gt)
    ov = sum(common.values())
    if not ov:
        return em, 0.0
    prec, rec = ov / len(pt), ov / len(gt)
    return em, 2 * prec * rec / (prec + rec)


def bleu(preds, refs):
    """Corpus BLEU-4 with add-1 smoothing, implemented locally so the lab has no NLTK dependency."""
    def ngrams(toks, n):
        return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
    precisions = []
    pred_len = ref_len = 0
    for p, r in zip(preds, refs):
        pt, rt = p.split(), r.split()
        pred_len += len(pt); ref_len += len(rt)
        for n in range(1, 5):
            if len(precisions) < n:
                precisions.append([0, 0])
            pc, rc = ngrams(pt, n), ngrams(rt, n)
            overlap = sum((pc & rc).values())
            # add-1 smoothing
            precisions[n - 1][0] += overlap + 1
            precisions[n - 1][1] += max(len(pt) - n + 1, 0) + 1
    ps = [a / b if b else 0.0 for a, b in precisions]
    geo = float(np.exp(np.mean(np.log([max(p, 1e-12) for p in ps]))))
    bp = 1.0 if pred_len > ref_len else (np.exp(1 - ref_len / pred_len) if pred_len else 0.0)
    return {"bleu": round(float(bp * geo), 4), "precisions": [round(p, 4) for p in ps],
            "bp": round(float(bp), 4), "n": len(preds)}


def recall_at_k(ranks, ks=(1, 5, 10)):
    out = {}
    n = max(len(ranks), 1)
    for k in ks:
        out[f"recall@{k}"] = round(sum(r <= k for r in ranks) / n, 4)
    mrr = sum((1.0 / r if r < 10**6 else 0.0) for r in ranks) / n
    out["mrr"] = round(mrr, 4)
    out["n"] = len(ranks)
    return out


# ---- hosted LLM (xAI if a key is present, otherwise local ollama) ----
USAGE_PATH = CACHE / "llm_usage.json"


def llm_usage():
    return json.loads(USAGE_PATH.read_text()) if USAGE_PATH.exists() else {
        "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "model": None, "backend": None,
    }


def _add_usage(be, usage):
    u = llm_usage()
    u["calls"] += 1
    u["model"] = be["model"]
    u["backend"] = "xai" if "x.ai" in be["url"] else "local"
    if usage:
        u["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        u["completion_tokens"] += int(usage.get("completion_tokens") or 0)
    USAGE_PATH.write_text(json.dumps(u, indent=1))
    return u


def llm_chat(messages, cache_path, max_tokens=24):
    """Cached chat. The API key is read from the environment only and is never written."""
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    be = hosted.backend()
    key = hashlib.sha256(json.dumps([be["model"], messages, max_tokens]).encode()).hexdigest()[:16]
    if key in cache and "content" in cache[key]:
        return cache[key]["content"]
    body = json.dumps({"model": be["model"], "messages": messages, "temperature": 0,
                       "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(be["url"], body, {"Content-Type": "application/json",
                                                   "Authorization": f"Bearer {be['key']}"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            payload = json.loads(r.read())
        content = payload["choices"][0]["message"]["content"]
        usage = payload.get("usage") or {}
    except Exception as e:
        content = f"[llm-error] {type(e).__name__}"
        usage = {}
    cache[key] = {"content": content, "usage": {k: usage.get(k) for k in
                  ("prompt_tokens", "completion_tokens", "total_tokens") if usage}}
    cache_path.write_text(json.dumps(cache, indent=0))
    _add_usage(be, usage)
    return content


def parse_triage(text):
    t = (text or "").lower()
    for lab in ("emergency", "urgent", "routine"):
        if re.search(rf"\b{lab}\b", t):
            return lab
    return "routine"


# ---- German vet phrase book for the short translation demo ----
TRANSLATION_PAIRS = [
    ("dog", "Hund"),
    ("cat", "Katze"),
    ("rabbit", "Kaninchen"),
    ("laboured breathing", "erschwerte Atmung"),
    ("bloated abdomen", "aufgeblähter Bauch"),
    ("pale gums", "bleiche Schleimhäute"),
    ("small cut on paw", "kleine Pfotenwunde"),
    ("booster vaccination due", "Auffrischungsimpfung fällig"),
    ("straining to urinate", "erschwertes Urinieren"),
    ("drinking more than usual", "trinkt mehr als gewöhnlich"),
    ("seizure this morning", "Krampfanfall heute Morgen"),
    ("collapsed in the garden", "im Garten zusammengebrochen"),
    ("limping on the left hind", "lahmt auf der linken Hintergliedmaße"),
    ("itchy ears", "juckende Ohren"),
    ("not eating", "frisst nicht"),
    ("no vomiting", "kein Erbrechen"),
    ("weight check", "Gewichtskontrolle"),
    ("diarrhoea", "Durchfall"),
    ("ate a packet of ibuprofen", "hat eine Packung Ibuprofen gefressen"),
    ("currently on gabapentin", "derzeit auf Gabapentin"),
    ("currently on meloxicam", "derzeit auf Meloxicam"),
    ("currently on carprofen", "derzeit auf Carprofen"),
    ("currently on cefovecin", "derzeit auf Cefovecin"),
    ("currently on maropitant", "derzeit auf Maropitant"),
    ("currently on buprenorphine", "derzeit auf Buprenorphin"),
    ("currently on amoxicillin-clavulanate", "derzeit auf Amoxicillin-Clavulansäure"),
    ("temperature 39.9C", "Temperatur 39,9C"),
    ("respiratory rate 60 per minute", "Atemfrequenz 60 pro Minute"),
    ("heart rate normal", "Herzfrequenz normal"),
    ("capillary refill time over two seconds", "Kapillarfüllungszeit über zwei Sekunden"),
    ("emergency", "Notfall"),
    ("urgent", "dringend"),
    ("routine", "routinemäßig"),
    ("admit now", "sofort aufnehmen"),
    ("call the owner back", "den Besitzer zurückrufen"),
    ("3 year old dog with laboured breathing", "3 Jahre alter Hund mit erschwerter Atmung"),
    ("11 year old cat with a bloated abdomen", "11 Jahre alte Katze mit aufgeblähtem Bauch"),
    ("7 year old dachshund ate a packet of ibuprofen",
     "7 Jahre alter Dackel hat eine Packung Ibuprofen gefressen"),
    ("5 year old rabbit with pale gums", "5 Jahre altes Kaninchen mit bleichen Schleimhäuten"),
    ("13 year old cat had a seizure this morning",
     "13 Jahre alte Katze hatte heute Morgen einen Krampfanfall"),
    ("2 year old dog straining to urinate", "2 Jahre alter Hund mit erschwertem Urinieren"),
    ("9 year old cat not eating", "9 Jahre alte Katze frisst nicht"),
    ("1 year old dog with diarrhoea since this morning",
     "1 Jahr alter Hund mit Durchfall seit heute Morgen"),
    ("the triage category is emergency", "die Dringlichkeitsstufe ist Notfall"),
    ("the triage category is urgent", "die Dringlichkeitsstufe ist dringend"),
    ("the triage category is routine", "die Dringlichkeitsstufe ist routinemäßig"),
    ("weight check and vaccination due", "Gewichtskontrolle und Impfung fällig"),
    ("quiet but responsive", "ruhig aber ansprechbar"),
    ("bright and alert", "wach und aufmerksam"),
]


def qa_pairs(text, label):
    f = fields(text)
    pairs = []
    if f["species"]:
        pairs.append(("What species is the patient?", f["species"]))
    if f["age"]:
        pairs.append(("How old is the patient?", f["age"]))
    if f["drugs"]:
        # prefer "currently on X" over ibuprofen ingestion when both appear
        on = [d for d in f["drugs"] if d != "ibuprofen"] or f["drugs"]
        pairs.append(("What medication is the patient on?", on[0]))
    temps = [v for v in f["vitals"] if v.lower().startswith("temp")]
    if temps:
        pairs.append(("What is the temperature?", temps[0]))
    rrs = [v for v in f["vitals"] if v.startswith("RR")]
    if rrs:
        pairs.append(("What is the respiratory rate?", rrs[0]))
    if f["complaints"]:
        pairs.append(("What is the presenting complaint?", f["complaints"][0]))
    return pairs


def mean_pool(last_hidden, attn):
    mask = attn.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)


def batches(n, bs, shuffle=True, seed=0):
    idx = list(range(n))
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]
