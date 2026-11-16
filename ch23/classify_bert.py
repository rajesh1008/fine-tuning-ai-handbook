"""Zero-shot, few-shot and fine-tuned triage classification on Juniper notes."""
from common import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import get_linear_schedule_with_warmup

CURVE_NS = [16, 32, 64, 128, 256, 512, 1024]
GROK_N = 40
MAX_LEN = 96
LR = 3e-4
BATCH = 8


def epochs_for(n):
    # bert-tiny needs enough optimiser steps; 5e-5 and a handful of updates barely moved the loss.
    steps_per = max(1, (n + BATCH - 1) // BATCH)
    return max(8, (160 + steps_per - 1) // steps_per)



def load_splits():
    train, dev, test = load_encoder("train"), load_encoder("dev"), load_encoder("test")
    return train, dev, test


def rule_predict(rows):
    return [keyword_label(r["text"]) for r in rows]


def train_tfidf(train, test):
    # [listing: tfidf]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000)
    Xtr = vec.fit_transform(r["text"] for r in train)
    clf = LogisticRegression(max_iter=400, C=2.0, class_weight="balanced")
    clf.fit(Xtr, [r["label"] for r in train])
    pred = clf.predict(vec.transform(r["text"] for r in test))
    # [/listing]
    return list(pred)


def train_bert(train, test, n, log, seed=0):
    set_seed(seed)
    tok = bert_tok()
    model = bert_clf(3)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    n_steps = max(1, (len(train) + BATCH - 1) // BATCH * epochs_for(n))
    sched = get_linear_schedule_with_warmup(opt, max(1, n_steps // 10), n_steps)
    model.train()
    t0 = time.time()
    losses = []
    # [listing: train-clf]
    for epoch in range(epochs_for(n)):
        for bi, idx in enumerate(batches(len(train), BATCH, seed=seed + epoch)):
            texts = [train[i]["text"] for i in idx]
            y = torch.tensor([LAB2ID[train[i]["label"]] for i in idx])
            enc = tok(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            loss = model(**enc, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            losses.append(float(loss.detach()))
    # [/listing]
    secs = time.time() - t0
    model.eval()
    pred = []
    with torch.no_grad():
        for i in range(0, len(test), 32):
            chunk = test[i:i + 32]
            enc = tok([r["text"] for r in chunk], padding=True, truncation=True,
                      max_length=MAX_LEN, return_tensors="pt")
            pred.extend(LABELS[i] for i in model(**enc).logits.argmax(-1).tolist())
    n_params = sum(p.numel() for p in model.parameters())
    release(model, opt)
    return pred, {"secs": round(secs, 2), "steps": n_steps, "final_loss": round(losses[-1], 4),
                  "first_loss": round(losses[0], 4), "params": n_params,
                  "epochs": epochs_for(n)}


def grok_predict(rows, shots, log, tag):
    be = hosted.backend()
    log(f"{tag} backend {be['model']} url-host {be['url'].split('/')[2]}")
    system = ("You are Juno Triage. Classify the veterinary telephone note as "
              "routine, urgent or emergency. Reply with one word only.")
    preds = []
    for r in rows:
        msgs = [{"role": "system", "content": system}]
        for s in shots:
            msgs.append({"role": "user", "content": s["text"]})
            msgs.append({"role": "assistant", "content": s["label"]})
        msgs.append({"role": "user", "content": r["text"]})
        reply = llm_chat(msgs, CACHE / "grok_classify.json", max_tokens=8)
        preds.append(parse_triage(reply))
    return preds, be["model"]


def main():
    train, dev, test = load_splits()
    print(f"== splits ==")
    print(f"train {len(train)} dev {len(dev)} test {len(test)}")
    print("train labels", dict(Counter(r['label'] for r in train)))
    print("test labels", dict(Counter(r['label'] for r in test)))

    def rules(log):
        pred = rule_predict(test)
        m = metrics_clf([r["label"] for r in test], pred)
        log(f"keyword rules  acc {m['accuracy']}  macro_f1 {m['macro_f1']}  "
            f"emergency_recall {m['recall']['emergency']}")
        return {"metrics": m, "pred": pred}

    cached("clf-rules", rules)

    # Grok zero-shot and 3-shot on a fixed 40-row slice of test
    def grok(log):
        subset = test[:GROK_N]
        shots = []
        for lab in LABELS:
            shots.append(next(r for r in train if r["label"] == lab))
        zpred, model = grok_predict(subset, [], log, "zero-shot")
        zm = metrics_clf([r["label"] for r in subset], zpred)
        log(f"zero-shot {model} n {GROK_N} acc {zm['accuracy']} macro_f1 {zm['macro_f1']}  "
            f"emergency_recall {zm['recall']['emergency']}")
        fpred, _ = grok_predict(subset, shots, log, "3-shot")
        fm = metrics_clf([r["label"] for r in subset], fpred)
        log(f"3-shot {model} n {GROK_N} acc {fm['accuracy']} macro_f1 {fm['macro_f1']}  "
            f"emergency_recall {fm['recall']['emergency']}")
        u = llm_usage()
        log(f"llm usage calls {u['calls']} prompt_tokens {u['prompt_tokens']} "
            f"completion_tokens {u['completion_tokens']} backend {u['backend']}")
        # also score rules and a bert/tfidf-later comparison on the same 40
        rm = metrics_clf([r["label"] for r in subset], rule_predict(subset))
        log(f"keyword rules on same {GROK_N}  acc {rm['accuracy']}  macro_f1 {rm['macro_f1']}")
        return {"n": GROK_N, "model": model, "zero_shot": zm, "few_shot": fm,
                "rules_subset": rm, "zero_pred": zpred, "few_pred": fpred,
                "gold": [r["label"] for r in subset], "usage": u}

    cached("clf-grok", grok)

    def curve(log):
        rows = []
        for n in CURVE_NS:
            sub = stratified(train, n, seed=0)
            counts = dict(Counter(r["label"] for r in sub))
            tpred = train_tfidf(sub, test)
            tm = metrics_clf([r["label"] for r in test], tpred)
            bpred, info = train_bert(sub, test, n, log)
            bm = metrics_clf([r["label"] for r in test], bpred)
            log(f"n {n} counts {counts}  tfidf acc {tm['accuracy']} f1 {tm['macro_f1']}  "
                f"bert acc {bm['accuracy']} f1 {bm['macro_f1']}  "
                f"emerg_rec {bm['recall']['emergency']}  "
                f"loss {info['first_loss']}->{info['final_loss']}  {info['secs']}s")
            rows.append({"n": n, "counts": counts, "tfidf": tm, "bert": bm, "train": info,
                         "bert_pred": bpred if n == CURVE_NS[-1] else None})
        # full train too, for the headline number
        n = len(train)
        tpred = train_tfidf(train, test)
        tm = metrics_clf([r["label"] for r in test], tpred)
        bpred, info = train_bert(train, test, n, log)
        bm = metrics_clf([r["label"] for r in test], bpred)
        log(f"n {n} full  tfidf acc {tm['accuracy']} f1 {tm['macro_f1']}  "
            f"bert acc {bm['accuracy']} f1 {bm['macro_f1']}  "
            f"emerg_rec {bm['recall']['emergency']}  "
            f"loss {info['first_loss']}->{info['final_loss']}  {info['secs']}s  params {info['params']}")
        rows.append({"n": n, "counts": dict(Counter(r['label'] for r in train)),
                     "tfidf": tm, "bert": bm, "train": info, "bert_pred": bpred})
        return {"rows": rows, "gold": [r["label"] for r in test]}

    cached("clf-curve", curve)
    print("== classify-done ==")


if __name__ == "__main__":
    main()
