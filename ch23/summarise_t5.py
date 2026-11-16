"""T5 summarisation with ROUGE, a short English-to-German translation demo, and extractive QA."""
from common import *
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

SUM_TRAIN, SUM_TEST = 256, 80
SUM_EPOCHS, SUM_BS, SUM_LR = 3, 1, 3e-4
SRC_LEN, TGT_LEN = 96, 48

QA_TRAIN, QA_TEST = 400, 120
QA_EPOCHS, QA_BS, QA_LR = 8, 8, 3e-4
QA_LEN = 128

TR_TRAIN, TR_TEST = 39, 10  # 49 pairs, last 10 held out
TR_EPOCHS, TR_BS, TR_LR = 8, 2, 3e-4


def pick_t5(log):
    """Prefer t5-small; fall back to t5-efficient-tiny if a load or step runs out of memory."""
    for name in (T5, T5_FALLBACK):
        try:
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForSeq2SeqLM.from_pretrained(name)
            n = sum(p.numel() for p in model.parameters())
            # probe one tiny step
            enc = tok("summarize: hello", return_tensors="pt")
            lab = tok("hi", return_tensors="pt")
            loss = model(**enc, labels=lab["input_ids"]).loss
            loss.backward()
            log(f"t5 backend {name}  params {n}  probe loss {float(loss):.4f}")
            release(model)
            return name, n
        except Exception as e:
            log(f"t5 backend {name} failed: {type(e).__name__}: {e}")
            release()
    raise RuntimeError("no T5 backend could be loaded")


def t5_train_eval(name, prefixed_src, targets, n_train, n_test, epochs, bs, lr, log, tag,
                  src_len=SRC_LEN, tgt_len=TGT_LEN):
    set_seed(0)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    train_src, train_tgt = prefixed_src[:n_train], targets[:n_train]
    test_src, test_tgt = prefixed_src[n_train:n_train + n_test], targets[n_train:n_train + n_test]
    n_steps = max(1, (len(train_src) + bs - 1) // bs * epochs)
    sched = get_linear_schedule_with_warmup(opt, max(1, n_steps // 10), n_steps)
    model.train()
    t0 = time.time()
    losses = []
    # [listing: t5-train]
    for epoch in range(epochs):
        for idx in batches(len(train_src), bs, seed=epoch):
            src = [train_src[i] for i in idx]
            tgt = [train_tgt[i] for i in idx]
            enc = tok(src, padding=True, truncation=True, max_length=src_len, return_tensors="pt")
            dec = tok(tgt, padding=True, truncation=True, max_length=tgt_len, return_tensors="pt")
            labels = dec["input_ids"].masked_fill(dec["input_ids"] == tok.pad_token_id, -100)
            loss = model(**enc, labels=labels).loss
            loss.backward()
            opt.step(); sched.step(); opt.zero_grad()
            losses.append(float(loss.detach()))
    # [/listing]
    secs = time.time() - t0
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(test_src), 4):
            enc = tok(test_src[i:i + 4], padding=True, truncation=True,
                      max_length=src_len, return_tensors="pt")
            out = model.generate(**enc, max_new_tokens=tgt_len, num_beams=1)
            preds.extend(tok.batch_decode(out, skip_special_tokens=True))
    log(f"{tag}  model {name}  train {len(train_src)} test {len(test_src)}  "
        f"loss {losses[0]:.3f}->{losses[-1]:.3f}  {secs:.1f}s")
    release(model, opt)
    return preds, test_tgt, test_src, {
        "secs": round(secs, 2), "first_loss": round(losses[0], 4),
        "final_loss": round(losses[-1], 4), "model": name,
        "n_train": len(train_src), "n_test": len(test_src),
    }


def extractive_baseline(text, label):
    """First clause plus the triage label: a cheap extractive summary."""
    first = re.split(r"[.;]", text, maxsplit=1)[0].strip()
    return f"{first}. Triage: {label}."


def train_qa(train, test, log):
    set_seed(0)
    tok = bert_tok()
    model = bert_qa()
    opt = torch.optim.AdamW(model.parameters(), lr=QA_LR)
    n_steps = max(1, (len(train) + QA_BS - 1) // QA_BS * QA_EPOCHS)
    sched = get_linear_schedule_with_warmup(opt, max(1, n_steps // 10), n_steps)
    model.train()
    t0 = time.time()
    losses = []
    for epoch in range(QA_EPOCHS):
        for idx in batches(len(train), QA_BS, seed=epoch):
            recs = [train[i] for i in idx]
            enc = tok([r["q"] for r in recs], [r["context"] for r in recs],
                      padding=True, truncation=True, max_length=QA_LEN,
                      return_offsets_mapping=True, return_tensors="pt")
            starts, ends = [], []
            for i, r in enumerate(recs):
                offs = enc["offset_mapping"][i].tolist()
                a0, a1 = r["start"], r["end"]
                s_id = e_id = 0
                for j, (s, e) in enumerate(offs):
                    if e <= s:
                        continue
                    # skip the question sequence (token_type_id 0) and use the context
                    if enc["token_type_ids"][i, j].item() != 1:
                        continue
                    if s <= a0 < e:
                        s_id = j
                    if s < a1 <= e or (s <= a0 < e):
                        e_id = j
                    elif s < a1 and e >= a1:
                        e_id = j
                starts.append(s_id); ends.append(e_id)
            enc.pop("offset_mapping")
            out = model(**enc, start_positions=torch.tensor(starts),
                        end_positions=torch.tensor(ends))
            out.loss.backward()
            opt.step(); sched.step(); opt.zero_grad()
            losses.append(float(out.loss.detach()))
    secs = time.time() - t0
    model.eval()
    preds, golds, ems, f1s, examples = [], [], [], [], []
    with torch.no_grad():
        for r in test:
            enc = tok(r["q"], r["context"], truncation=True, max_length=QA_LEN,
                      return_offsets_mapping=True, return_tensors="pt")
            offs = enc.pop("offset_mapping")[0].tolist()
            out = model(**enc)
            sl, el = out.start_logits[0], out.end_logits[0]
            best, s, e = -1e9, 0, 0
            for i in range(len(sl)):
                if offs[i][1] <= offs[i][0]:
                    continue
                for j in range(i, min(i + 20, len(el))):
                    if offs[j][1] <= offs[j][0]:
                        continue
                    sc = float(sl[i] + el[j])
                    if sc > best:
                        best, s, e = sc, i, j
            start_ch, end_ch = offs[s][0], offs[e][1]
            pred = r["context"][start_ch:end_ch] if end_ch > start_ch else ""
            em, f1 = qa_em_f1(pred, r["a"])
            preds.append(pred); golds.append(r["a"]); ems.append(em); f1s.append(f1)
            if len(examples) < 5:
                examples.append({"q": r["q"], "gold": r["a"], "pred": pred, "em": em, "f1": round(f1, 3)})
    log(f"qa  train {len(train)} test {len(test)}  EM {sum(ems)/len(ems):.3f}  "
        f"F1 {sum(f1s)/len(f1s):.3f}  loss {losses[0]:.3f}->{losses[-1]:.3f}  {secs:.1f}s")
    for ex in examples:
        log(f"  Q {ex['q']!r}  gold {ex['gold']!r}  pred {ex['pred']!r}  em {ex['em']} f1 {ex['f1']}")
    release(model, opt)
    return {"em": round(sum(ems) / len(ems), 4), "f1": round(sum(f1s) / len(f1s), 4),
            "n": len(test), "secs": round(secs, 2), "first_loss": round(losses[0], 4),
            "final_loss": round(losses[-1], 4), "examples": examples}


def make_qa(rows, cap):
    out = []
    for r in rows:
        for q, a in qa_pairs(r["text"], r["label"]):
            start = r["text"].lower().find(a.lower())
            if start < 0:
                continue
            out.append({"q": q, "a": r["text"][start:start + len(a)],
                        "start": start, "end": start + len(a), "context": r["text"]})
            if len(out) >= cap:
                return out
    return out


def grok_summaries(rows, log, n=16):
    be = hosted.backend()
    log(f"grok summaries backend {be['model']}")
    preds, refs = [], []
    system = ("You write one-sentence veterinary telephone summaries. "
              "Mention age, species, main complaint and any vital sign, then 'Triage: <label>'. "
              "Do not invent facts.")
    for r in rows[:n]:
        gold = gold_summary(r["text"], r["label"])
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": f"Note:\n{r['text']}\nLabel: {r['label']}"}]
        reply = llm_chat(msgs, CACHE / "grok_summaries.json", max_tokens=60)
        preds.append(reply.replace("\n", " ").strip())
        refs.append(gold)
    scores = rouge_scores(preds, refs)
    log(f"grok summaries n {n}  R1 {scores['rouge1']['f']}  R2 {scores['rouge2']['f']}  "
        f"RL {scores['rougeL']['f']}")
    if preds:
        log(f"  sample pred: {preds[0][:160]}")
        log(f"  sample gold: {refs[0]}")
    return {"n": n, "model": be["model"], "rouge": scores, "preds": preds[:3], "refs": refs[:3]}


def main():
    train_rows, test_rows = load_encoder("train"), load_encoder("test")

    def backend(log):
        name, n = pick_t5(log)
        return {"name": name, "params": n}

    be = cached("t5-backend", backend)
    name = be["name"]

    def summarise(log):
        rows = train_rows[:SUM_TRAIN] + test_rows[:SUM_TEST]
        src = [f"summarize: {r['text']}" for r in rows]
        tgt = [gold_summary(r["text"], r["label"]) for r in rows]
        preds, refs, srcs, info = t5_train_eval(
            name, src, tgt, SUM_TRAIN, SUM_TEST, SUM_EPOCHS, SUM_BS, SUM_LR, log, "t5-sum")
        scores = rouge_scores(preds, refs)
        log(f"t5 rouge  R1 {scores['rouge1']['f']}  R2 {scores['rouge2']['f']}  RL {scores['rougeL']['f']}")
        # extractive baseline on the same test rows
        base = [extractive_baseline(r["text"], r["label"]) for r in test_rows[:SUM_TEST]]
        bscores = rouge_scores(base, refs)
        log(f"extractive rouge  R1 {bscores['rouge1']['f']}  R2 {bscores['rouge2']['f']}  "
            f"RL {bscores['rougeL']['f']}")
        for i in range(min(3, len(preds))):
            log(f"  gold: {refs[i]}")
            log(f"  t5:   {preds[i]}")
            log(f"  ext:  {base[i][:160]}")
        return {"t5": scores, "extractive": bscores, "info": info,
                "samples": [{"gold": refs[i], "t5": preds[i], "ext": base[i]}
                            for i in range(min(5, len(preds)))]}

    cached("t5-sum", summarise)

    def translate(log):
        pairs = list(TRANSLATION_PAIRS)
        assert len(pairs) == TR_TRAIN + TR_TEST, (len(pairs), TR_TRAIN, TR_TEST)
        src = [f"translate English to German: {en}" for en, _ in pairs]
        tgt = [de for _, de in pairs]
        # Frozen T5-small can already translate; score it first, then fine-tune.
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSeq2SeqLM.from_pretrained(name)
        model.eval()
        frozen = []
        with torch.no_grad():
            for s in src[TR_TRAIN:]:
                enc = tok(s, return_tensors="pt", truncation=True, max_length=64)
                out = model.generate(**enc, max_new_tokens=32, num_beams=1)
                frozen.append(tok.decode(out[0], skip_special_tokens=True))
        release(model)
        gold = tgt[TR_TRAIN:]
        fr = bleu(frozen, gold)
        log(f"t5 frozen translation BLEU {fr['bleu']}  bp {fr['bp']}")
        for p, g in zip(frozen, gold):
            log(f"  frozen: {p!r}  gold: {g!r}")
        preds, refs, _, info = t5_train_eval(
            name, src, tgt, TR_TRAIN, TR_TEST, TR_EPOCHS, TR_BS, TR_LR, log, "t5-translate",
            src_len=64, tgt_len=32)
        ft = bleu(preds, refs)
        em = sum(normalize_qa(p) == normalize_qa(g) for p, g in zip(preds, refs)) / max(len(refs), 1)
        log(f"t5 fine-tuned translation BLEU {ft['bleu']}  exact {em:.3f}")
        for p, g in zip(preds, refs):
            log(f"  ft: {p!r}  gold: {g!r}")
        return {"frozen": fr, "finetuned": ft, "exact": round(em, 4),
                "frozen_preds": frozen, "ft_preds": preds, "gold": gold, "info": info}

    cached("t5-translate", translate)

    def qa(log):
        tr = make_qa(train_rows, QA_TRAIN)
        te = make_qa(test_rows, QA_TEST)
        log(f"qa pairs train {len(tr)} test {len(te)}")
        return train_qa(tr, te, log)

    cached("qa-extractive", qa)

    def grok(log):
        return grok_summaries(test_rows, log, n=16)

    cached("t5-grok-sum", grok)
    print("== t5-done ==")


if __name__ == "__main__":
    main()
