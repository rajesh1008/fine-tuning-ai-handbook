"""Token-classification NER for drugs, doses/vitals, species and complaints, plus a subword misalignment failure."""
from common import *
from transformers import get_linear_schedule_with_warmup

N_TRAIN, N_TEST = 512, 200
MAX_LEN = 128
BATCH, EPOCHS, LR = 8, 10, 3e-4


def build(rows):
    out = []
    for r in rows:
        spans = extract(r["text"])
        if not spans:
            continue
        rec = {"text": r["text"], "label": r.get("label"), "spans": spans}
        out.append(rec)
    return out


def run_model(train, test, align_fn, log, tag):
    set_seed(0)
    tok = bert_tok()
    model = bert_ner(len(BIO))
    # Down-weight the abundant O tag so the head has to learn entity types.
    class_weight = torch.ones(len(BIO)); class_weight[BIO2ID['O']] = 0.25
    packed = []
    for r in train:
        enc, labels = align_fn(r["text"], r["spans"], tok, MAX_LEN)
        packed.append((enc, labels))
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    n_steps = max(1, (len(packed) + BATCH - 1) // BATCH * EPOCHS)
    sched = get_linear_schedule_with_warmup(opt, max(1, n_steps // 10), n_steps)
    model.train()
    t0 = time.time()
    losses = []
    def pad_batch(chunk):
        maxl = max(len(c[0]["input_ids"]) for c in chunk)
        ids, mask, lab = [], [], []
        for enc, labels in chunk:
            pad = maxl - len(enc["input_ids"])
            ids.append(enc["input_ids"] + [tok.pad_token_id] * pad)
            mask.append(enc["attention_mask"] + [0] * pad)
            lab.append(labels + [-100] * pad)
        return torch.tensor(ids), torch.tensor(mask), torch.tensor(lab)

    # [listing: train-ner]
    for epoch in range(EPOCHS):
        order = list(range(len(packed)))
        random.Random(epoch).shuffle(order)
        for i in range(0, len(order), BATCH):
            ids, mask, lab = pad_batch([packed[j] for j in order[i:i + BATCH]])
            logits = model(input_ids=ids, attention_mask=mask).logits
            loss = torch.nn.functional.cross_entropy(logits.view(-1, len(BIO)), lab.view(-1),
                                                     weight=class_weight, ignore_index=-100)
            loss.backward()
            opt.step(); sched.step(); opt.zero_grad()
            losses.append(float(loss.detach()))
    # [/listing]
    secs = time.time() - t0
    model.eval()
    gold, pred, examples = [], [], []
    with torch.no_grad():
        for r in test:
            enc, _ = align_correct(r["text"], r["spans"], tok, MAX_LEN)  # eval always on true offsets
            ids = torch.tensor([enc["input_ids"]])
            mask = torch.tensor([enc["attention_mask"]])
            tags = model(input_ids=ids, attention_mask=mask).logits[0].argmax(-1).tolist()
            ents = decode_entities(r["text"], enc["offset_mapping"], tags)
            gold.append(r["spans"])
            pred.append(ents)
            if len(examples) < 4:
                examples.append({"text": r["text"][:180], "gold": r["spans"], "pred": ents})
    scores = entity_f1(gold, pred)
    log(f"{tag}  n_train {len(train)} n_test {len(test)}  "
        f"f1 {scores['f1']}  P {scores['precision']}  R {scores['recall']}  "
        f"loss {losses[0]:.3f}->{losses[-1]:.3f}  {secs:.1f}s")
    for typ, s in scores["per_type"].items():
        log(f"  {typ}: f1 {s['f1']}  P {s['precision']}  R {s['recall']}  tp {s['tp']} fp {s['fp']} fn {s['fn']}")
    release(model, opt)
    return {"scores": scores, "secs": round(secs, 2), "first_loss": round(losses[0], 4),
            "final_loss": round(losses[-1], 4), "examples": examples,
            "n_train": len(train), "n_test": len(test)}


def subword_stats(log, rows, tok):
    """How often a gold entity is split into more than one WordPiece."""
    splits = Counter(); n = 0; multi = 0
    examples = []
    for r in rows:
        for s in r["spans"]:
            pieces = tok.tokenize(s["text"])
            n += 1
            if len(pieces) > 1:
                multi += 1
                splits[s["type"]] += 1
                if len(examples) < 6 and s["type"] == "DRUG":
                    examples.append({"text": s["text"], "pieces": pieces, "type": s["type"]})
    frac = multi / n if n else 0
    log(f"entities {n}  multi-subword {multi} ({frac:.3f})  by type {dict(splits)}")
    for e in examples:
        log(f"  {e['type']} {e['text']!r} -> {e['pieces']}")
    return {"n": n, "multi": multi, "frac": round(frac, 4), "by_type": dict(splits),
            "examples": examples}


def main():
    raw_train, raw_test = load_encoder("train"), load_encoder("test")
    train, test = build(raw_train)[:N_TRAIN], build(raw_test)[:N_TEST]
    print("== ner-data ==")
    print(f"usable train {len(build(raw_train))} test {len(build(raw_test))}  "
          f"using {len(train)}/{len(test)}")
    typ_counts = Counter(s["type"] for r in train for s in r["spans"])
    print("train entity counts", dict(typ_counts))

    def stats(log):
        tok = bert_tok()
        return subword_stats(log, train + test, tok)

    cached("ner-subwords", stats)

    def honest(log):
        return run_model(train, test, align_correct, log, "aligned")

    cached("ner-aligned", honest)

    def broken(log):
        return run_model(train, test, align_broken, log, "misaligned")

    cached("ner-misaligned", broken)

    # A single note walkthrough for the sequence diagram numbers
    def walkthrough(log):
        tok = bert_tok()
        note = next(r for r in test if any(s["type"] == "DRUG" and "-" in s["text"] for s in r["spans"]))
        enc, labels = align_correct(note["text"], note["spans"], tok, MAX_LEN)
        broken_enc, broken_lab = align_broken(note["text"], note["spans"], tok, MAX_LEN)
        tokens = tok.convert_ids_to_tokens(enc["input_ids"])
        rows = []
        for tok_, (s, e), lab, blab in zip(tokens, enc["offset_mapping"], labels, broken_lab):
            rows.append({"tok": tok_, "span": note["text"][s:e] if e > s else "",
                         "gold": ID2BIO.get(lab, "IGN") if lab != -100 else "IGN",
                         "broken": ID2BIO.get(blab, "O") if blab != -100 else "IGN"})
        log(f"note: {note['text'][:200]}")
        log(f"gold spans: {note['spans']}")
        for row in rows:
            if row["gold"] != "IGN" or row["tok"].startswith("["):
                log(f"  {row['tok']:16s} {row['span']!r:20s} gold={row['gold']:12s} broken={row['broken']}")
        n_diff = sum(1 for a, b in zip(labels, broken_lab) if a != b and not (a == -100 and b == 0))
        # count positions where gold is I- or B- and broken disagrees
        disagree = 0
        entity_pos = 0
        for a, b in zip(labels, broken_lab):
            gold = ID2BIO.get(a, "IGN") if a != -100 else "IGN"
            br = ID2BIO.get(b, "O") if b != -100 else "IGN"
            if gold.startswith(("B-", "I-")):
                entity_pos += 1
                if gold != br:
                    disagree += 1
        log(f"entity token positions {entity_pos}  broken disagrees on {disagree}")
        return {"text": note["text"], "spans": note["spans"], "rows": rows,
                "entity_pos": entity_pos, "disagree": disagree}

    cached("ner-walkthrough", walkthrough)
    print("== ner-done ==")


if __name__ == "__main__":
    main()
