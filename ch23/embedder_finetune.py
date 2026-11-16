"""Fine-tune a MiniLM-class bi-encoder and a bert-tiny reranker; score recall@k on Juniper notes."""
from common import *
from transformers import (AutoModel, AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

N_TRAIN_Q, N_TEST_Q = 256, 80
EPOCHS, BS, LR = 3, 8, 2e-5
MAX_LEN = 96
TEMP = 0.05
TOP_N = 20  # rerank this many frozen/fine-tuned hits


def make_queries(rows, paraphrase_map=None):
    """One query per note, built from extracted fields, optionally replaced by a hosted paraphrase."""
    out = []
    for r in rows:
        f = fields(r["text"])
        bits = []
        if f["species"]:
            bits.append(f["species"])
        bits.extend(f["complaints"][:2])
        if f["drugs"]:
            bits.append("on " + f["drugs"][0] if f["drugs"][0] != "ibuprofen"
                        else "ibuprofen ingestion")
        if f["vitals"]:
            bits.append(f["vitals"][0])
        q = " ".join(bits) if bits else r["text"].split(".")[0][:80]
        if paraphrase_map and r.get("id") in paraphrase_map:
            q = paraphrase_map[r["id"]]
        out.append({"id": r["id"], "query": q, "text": r["text"], "meta": r.get("meta", {})})
    return out


def hosted_paraphrases(items, log, n=80):
    """Ask the hosted model for retrieval queries; fall back to the template query on error."""
    be = hosted.backend()
    log(f"query paraphrases backend {be['model']} n {n}")
    mapping = {}
    for it in items[:n]:
        msgs = [
            {"role": "system",
             "content": "Rewrite the veterinary note as a short search query, at most 12 words. "
                        "Do not invent a diagnosis. Reply with the query only."},
            {"role": "user", "content": it["text"]},
        ]
        reply = llm_chat(msgs, CACHE / "grok_queries.json", max_tokens=24)
        q = reply.replace("\n", " ").strip().strip('"')
        if q and not q.startswith("[llm-error]"):
            mapping[it["id"]] = q
    log(f"paraphrases kept {len(mapping)} / {n}")
    for i, it in enumerate(items[:min(5, n)]):
        log(f"  {it['id']}: template {it['query']!r}  hosted {mapping.get(it['id'], '—')!r}")
    return mapping


def encode(model, tok, texts, bs=16):
    model.eval()
    vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True,
                      max_length=MAX_LEN, return_tensors="pt")
            hidden = model(**enc).last_hidden_state
            v = torch.nn.functional.normalize(mean_pool(hidden, enc["attention_mask"]), dim=-1)
            vecs.append(v)
    return torch.cat(vecs, 0)


def ranks_against(query_vecs, doc_vecs, gold_index):
    # gold_index[i] is the corpus row of the gold document for query i
    sim = query_vecs @ doc_vecs.T
    ranks = []
    for i, g in enumerate(gold_index):
        order = torch.argsort(sim[i], descending=True).tolist()
        ranks.append(order.index(g) + 1)
    return ranks, sim


def train_biencoder(pairs, log):
    set_seed(0)
    tok = AutoTokenizer.from_pretrained(MINILM)
    model = AutoModel.from_pretrained(MINILM)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    n_steps = max(1, (len(pairs) + BS - 1) // BS * EPOCHS)
    sched = get_linear_schedule_with_warmup(opt, max(1, n_steps // 10), n_steps)
    model.train()
    t0 = time.time()
    losses = []
    # [listing: infonce]
    for epoch in range(EPOCHS):
        for idx in batches(len(pairs), BS, seed=epoch):
            q = [pairs[i]["query"] for i in idx]
            d = [pairs[i]["text"] for i in idx]
            qe = tok(q, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            de = tok(d, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            qv = torch.nn.functional.normalize(mean_pool(model(**qe).last_hidden_state, qe["attention_mask"]), dim=-1)
            dv = torch.nn.functional.normalize(mean_pool(model(**de).last_hidden_state, de["attention_mask"]), dim=-1)
            logits = (qv @ dv.T) / TEMP
            loss = torch.nn.functional.cross_entropy(logits, torch.arange(len(idx)))
            loss.backward()
            opt.step(); sched.step(); opt.zero_grad()
            losses.append(float(loss.detach()))
    # [/listing]
    secs = time.time() - t0
    log(f"biencoder  pairs {len(pairs)}  loss {losses[0]:.3f}->{losses[-1]:.3f}  {secs:.1f}s")
    return model, tok, {"secs": round(secs, 2), "first_loss": round(losses[0], 4),
                        "final_loss": round(losses[-1], 4), "n": len(pairs)}


def train_reranker(triples, log):
    """triples: dicts with query, text, label (1 or 0)."""
    set_seed(0)
    tok = bert_tok()
    model = bert_ranker()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    n_steps = max(1, (len(triples) + 16 - 1) // 16 * 3)
    sched = get_linear_schedule_with_warmup(opt, max(1, n_steps // 10), n_steps)
    model.train()
    t0 = time.time()
    losses = []
    for epoch in range(3):
        for idx in batches(len(triples), 16, seed=epoch):
            recs = [triples[i] for i in idx]
            enc = tok([r["query"] for r in recs], [r["text"] for r in recs],
                      padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            y = torch.tensor([r["label"] for r in recs], dtype=torch.float)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(**enc).logits.squeeze(-1), y)
            loss.backward()
            opt.step(); sched.step(); opt.zero_grad()
            losses.append(float(loss.detach()))
    secs = time.time() - t0
    log(f"reranker  triples {len(triples)}  loss {losses[0]:.3f}->{losses[-1]:.3f}  {secs:.1f}s")
    return model, tok, {"secs": round(secs, 2), "first_loss": round(losses[0], 4),
                        "final_loss": round(losses[-1], 4), "n": len(triples)}


def rerank(model, tok, queries, corpus, cand_indices):
    """cand_indices[i] is a list of corpus indices for query i (the current top-N)."""
    model.eval()
    new_ranks = []
    with torch.no_grad():
        for i, q in enumerate(queries):
            cands = cand_indices[i]
            enc = tok([q] * len(cands), [corpus[j] for j in cands],
                      padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            scores = model(**enc).logits.squeeze(-1)
            if scores.ndim == 0:
                scores = scores.unsqueeze(0)
            order = torch.argsort(scores, descending=True).tolist()
            new_ranks.append([cands[j] for j in order])
    return new_ranks


def main():
    train_docs, test_docs = load_retrieval("train"), load_retrieval("test")
    # Template queries first, then overwrite a subset with hosted paraphrases
    train_q = make_queries(train_docs)
    test_q = make_queries(test_docs)

    def paras(log):
        # paraphrase test queries (and a slice of train) so retrieval is not a lexical copy of the note
        test_map = hosted_paraphrases(test_q, log, n=N_TEST_Q)
        train_map = hosted_paraphrases(train_q, log, n=min(64, N_TRAIN_Q))
        return {"test": test_map, "train": train_map}

    maps = cached("embed-paraphrases", paras)
    train_q = make_queries(train_docs, maps.get("train"))
    test_q = make_queries(test_docs, maps.get("test"))
    train_pairs = train_q[:N_TRAIN_Q]
    test_pairs = test_q[:N_TEST_Q]
    corpus = [d["text"] for d in test_docs]
    gold_index = [next(i for i, d in enumerate(test_docs) if d["id"] == p["id"]) for p in test_pairs]
    queries = [p["query"] for p in test_pairs]

    def frozen(log):
        tok = AutoTokenizer.from_pretrained(MINILM)
        model = AutoModel.from_pretrained(MINILM)
        n = sum(p.numel() for p in model.parameters())
        qv = encode(model, tok, queries)
        dv = encode(model, tok, corpus)
        ranks, _ = ranks_against(qv, dv, gold_index)
        scores = recall_at_k(ranks)
        log(f"frozen MiniLM params {n}  " +
            "  ".join(f"{k} {v}" for k, v in scores.items()))
        # median and worst ranks for the prose
        log(f"  median rank {float(np.median(ranks)):.1f}  worst {max(ranks)}  "
            f"unfound {sum(r > 10 for r in ranks)}")
        release(model)
        return {"scores": scores, "ranks": ranks, "params": n,
                "sample": [{"id": test_pairs[i]["id"], "query": queries[i], "rank": ranks[i]}
                           for i in range(min(5, len(ranks)))]}

    fr = cached("embed-frozen", frozen)

    def finetuned(log):
        model, tok, info = train_biencoder(train_pairs, log)
        qv = encode(model, tok, queries)
        dv = encode(model, tok, corpus)
        ranks, sim = ranks_against(qv, dv, gold_index)
        scores = recall_at_k(ranks)
        log("fine-tuned MiniLM  " + "  ".join(f"{k} {v}" for k, v in scores.items()))
        log(f"  median rank {float(np.median(ranks)):.1f}  worst {max(ranks)}")
        # stash top-N candidates for the reranker
        topn = []
        for i in range(len(queries)):
            topn.append(torch.argsort(sim[i], descending=True)[:TOP_N].tolist())
        # build triples from frozen-style in-batch plus random negatives on train
        release(model)
        return {"scores": scores, "ranks": ranks, "info": info, "topn": topn,
                "sample": [{"id": test_pairs[i]["id"], "query": queries[i], "rank": ranks[i]}
                           for i in range(min(5, len(ranks)))]}

    ft = cached("embed-finetuned", finetuned)

    def rerank_run(log):
        # Train triples: each train pair is a positive; two random other notes are negatives
        rng = random.Random(0)
        triples = []
        pool = train_docs
        for p in train_pairs:
            triples.append({"query": p["query"], "text": p["text"], "label": 1})
            negs = 0
            guard = 0
            while negs < 2 and guard < 20:
                other = rng.choice(pool)
                guard += 1
                if other["id"] == p["id"]:
                    continue
                triples.append({"query": p["query"], "text": other["text"], "label": 0})
                negs += 1
        model, tok, info = train_reranker(triples, log)
        # candidates: top-N from the fine-tuned bi-encoder
        topn = ft["topn"]
        ordered = rerank(model, tok, queries, corpus, topn)
        ranks = []
        for i, gold in enumerate(gold_index):
            try:
                ranks.append(ordered[i].index(gold) + 1)
            except ValueError:
                # gold was not in the top-N, keep the bi-encoder rank
                ranks.append(max(ft["ranks"][i], TOP_N + 1))
        scores = recall_at_k(ranks)
        log("reranked top-%d  " % TOP_N + "  ".join(f"{k} {v}" for k, v in scores.items()))
        log(f"  median rank {float(np.median(ranks)):.1f}  worst {max(ranks)}")
        # how often gold was inside the top-N already
        in_topn = sum(g in c for g, c in zip(gold_index, topn)) / len(gold_index)
        log(f"  gold already in bi-encoder top-{TOP_N}: {in_topn:.3f}")
        release(model)
        return {"scores": scores, "ranks": ranks, "info": info, "in_topn": round(in_topn, 4)}

    cached("embed-rerank", rerank_run)
    print("== embed-done ==")


if __name__ == "__main__":
    main()
