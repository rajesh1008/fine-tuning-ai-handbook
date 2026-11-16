"""Tables, figures and scoreboard rows for Chapter 23."""
from common import *
from kiln import plots
from kiln.scoreboard import Scoreboard
import numpy as np

R = results()


def V(key):
    return R[key]["value"]


# ---- classification curve: the required few-shot versus fine-tuned plot ----
print("== clf-headline ==")
rules = V("clf-rules")["metrics"]
print(f"keyword rules  acc {rules['accuracy']}  macro_f1 {rules['macro_f1']}  "
      f"emergency_recall {rules['recall']['emergency']}")
grok = V("clf-grok")
print(f"grok model {grok['model']} n {grok['n']}")
print(f"zero-shot  acc {grok['zero_shot']['accuracy']}  macro_f1 {grok['zero_shot']['macro_f1']}  "
      f"emergency_recall {grok['zero_shot']['recall']['emergency']}")
print(f"3-shot     acc {grok['few_shot']['accuracy']}  macro_f1 {grok['few_shot']['macro_f1']}  "
      f"emergency_recall {grok['few_shot']['recall']['emergency']}")
print(f"rules on same {grok['n']}  macro_f1 {grok['rules_subset']['macro_f1']}")

curve = V("clf-curve")
print("== clf-curve ==")
print(f"{'n':>6s} {'tfidf_f1':>9s} {'bert_f1':>8s} {'bert_acc':>9s} {'emerg_r':>8s} {'secs':>7s}")
for r in curve["rows"]:
    print(f"{r['n']:6d} {r['tfidf']['macro_f1']:9.4f} {r['bert']['macro_f1']:8.4f} "
          f"{r['bert']['accuracy']:9.4f} {r['bert']['recall']['emergency']:8.4f} "
          f"{r['train']['secs']:7.1f}")
full = curve["rows"][-1]
print(f"full-train params {full['train']['params']}  "
      f"loss {full['train']['first_loss']}->{full['train']['final_loss']}")

# Plot
xs = [r["n"] for r in curve["rows"]]
f, ax = plots.fig(6.2, 4.1)
ax.plot(xs, [r["bert"]["macro_f1"] for r in curve["rows"]], **plots.STYLES[0],
        label="Fine-tuned BERT-tiny")
ax.plot(xs, [r["tfidf"]["macro_f1"] for r in curve["rows"]], **plots.STYLES[1],
        label="TF-IDF + logistic regression")
ax.axhline(grok["zero_shot"]["macro_f1"], color=plots.PALETTE[2], ls=":", lw=1.8,
           label=f"Hosted model, zero-shot (n={grok['n']})")
ax.axhline(grok["few_shot"]["macro_f1"], color=plots.PALETTE[3], ls="--", lw=1.8,
           label=f"Hosted model, 3-shot (n={grok['n']})")
ax.axhline(rules["macro_f1"], color=plots.PALETTE[4] if len(plots.PALETTE) > 4 else "#6a4c93",
           ls="-.", lw=1.4, label="Keyword rules, full test")
ax.set_xscale("log", base=2)
ax.set_xticks(xs)
ax.set_xticklabels([str(x) for x in xs])
ax.set_xlabel("Number of labelled training notes")
ax.set_ylabel("Macro-F1 on the 400-note test set")
ax.set_ylim(0, 1.02)
ax.legend(frameon=False, fontsize=8)
plots.save(f, 23, "fewshot_vs_finetune")
print("wrote figures/ch23/fewshot_vs_finetune.png")

# Confusion for the full BERT
cm = np.array(full["bert"]["cm"])
f, ax = plots.fig(5.4, 4.2)
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(LABELS); ax.set_yticklabels(LABELS)
ax.set_xlabel("Predicted"); ax.set_ylabel("Gold")
for i in range(3):
    for j in range(3):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "#14283c")
f.colorbar(im, ax=ax, fraction=0.046)
plots.save(f, 23, "clf_confusion")
print("wrote figures/ch23/clf_confusion.png")

print("== ner ==")
al, br = V("ner-aligned"), V("ner-misaligned")
sw = V("ner-subwords")
wt = V("ner-walkthrough")
print(f"multi-subword entities {sw['multi']} / {sw['n']}  frac {sw['frac']}")
print(f"aligned   f1 {al['scores']['f1']}  P {al['scores']['precision']}  R {al['scores']['recall']}")
print(f"misaligned f1 {br['scores']['f1']}  P {br['scores']['precision']}  R {br['scores']['recall']}")
print("aligned per type")
for t, s in al["scores"]["per_type"].items():
    print(f"  {t}: f1 {s['f1']}  P {s['precision']}  R {s['recall']}")
print("misaligned per type")
for t, s in br["scores"]["per_type"].items():
    print(f"  {t}: f1 {s['f1']}  P {s['precision']}  R {s['recall']}")
print(f"walkthrough disagrees {wt['disagree']} / {wt['entity_pos']}")

types = ENTITY_TYPES
f, ax = plots.fig(6.2, 4.0)
x = np.arange(len(types))
w = 0.36
ax.bar(x - w/2, [al["scores"]["per_type"][t]["f1"] for t in types], w,
       color=plots.PALETTE[0], hatch=plots.HATCH[0], label="Correct subword alignment")
ax.bar(x + w/2, [br["scores"]["per_type"][t]["f1"] for t in types], w,
       color=plots.PALETTE[1], hatch=plots.HATCH[1], label="Misaligned word-to-piece labels")
ax.set_xticks(x); ax.set_xticklabels(types)
ax.set_ylabel("Entity-level F1")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8)
plots.save(f, 23, "ner_alignment")
print("wrote figures/ch23/ner_alignment.png")

f, ax = plots.fig(5.6, 3.8)
ax.bar([0, 1], [al["scores"]["f1"], br["scores"]["f1"]], color=plots.PALETTE[:2],
       hatch=plots.HATCH[:2])
ax.set_xticks([0, 1]); ax.set_xticklabels(["Aligned", "Misaligned"])
ax.set_ylabel("Micro entity F1")
ax.set_ylim(0, 1.05)
for i, v in enumerate([al["scores"]["f1"], br["scores"]["f1"]]):
    ax.text(i, v + 0.02, f"{v:.3f}", ha="center")
plots.save(f, 23, "ner_f1")
print("wrote figures/ch23/ner_f1.png")

print("== summarise ==")
be = V("t5-backend")
sm = V("t5-sum")
print(f"t5 model {be['name']}  params {be['params']}")
print(f"t5     R1 {sm['t5']['rouge1']['f']}  R2 {sm['t5']['rouge2']['f']}  RL {sm['t5']['rougeL']['f']}  "
      f"secs {sm['info']['secs']}  loss {sm['info']['first_loss']}->{sm['info']['final_loss']}")
print(f"extract R1 {sm['extractive']['rouge1']['f']}  R2 {sm['extractive']['rouge2']['f']}  "
      f"RL {sm['extractive']['rougeL']['f']}")
gs = V("t5-grok-sum")
print(f"grok summaries n {gs['n']}  R1 {gs['rouge']['rouge1']['f']}  RL {gs['rouge']['rougeL']['f']}")
tr = V("t5-translate")
print(f"translate frozen BLEU {tr['frozen']['bleu']}  fine-tuned BLEU {tr['finetuned']['bleu']}  "
      f"exact {tr['exact']}")
qa = V("qa-extractive")
print(f"extractive QA  EM {qa['em']}  F1 {qa['f1']}  n {qa['n']}  "
      f"loss {qa['first_loss']}->{qa['final_loss']}  {qa['secs']}s")

f, ax = plots.fig(6.2, 4.0)
labels_r = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
keys = ["rouge1", "rouge2", "rougeL"]
x = np.arange(3); w = 0.25
ax.bar(x - w, [sm["t5"][k]["f"] for k in keys], w, color=plots.PALETTE[0],
       hatch=plots.HATCH[0], label="Fine-tuned T5")
ax.bar(x, [sm["extractive"][k]["f"] for k in keys], w, color=plots.PALETTE[1],
       hatch=plots.HATCH[1], label="Extractive baseline")
ax.bar(x + w, [gs["rouge"][k]["f"] for k in keys], w, color=plots.PALETTE[2],
       hatch=plots.HATCH[2], label="Hosted model summaries")
ax.set_xticks(x); ax.set_xticklabels(labels_r)
ax.set_ylabel("F-measure")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8)
plots.save(f, 23, "rouge")
print("wrote figures/ch23/rouge.png")

f, ax = plots.fig(5.4, 3.8)
ax.bar([0, 1], [tr["frozen"]["bleu"], tr["finetuned"]["bleu"]], color=plots.PALETTE[:2],
       hatch=plots.HATCH[:2])
ax.set_xticks([0, 1]); ax.set_xticklabels(["Frozen T5", "Fine-tuned T5"])
ax.set_ylabel("Corpus BLEU")
ax.set_ylim(0, max(0.2, max(tr["frozen"]["bleu"], tr["finetuned"]["bleu"]) * 1.25))
for i, v in enumerate([tr["frozen"]["bleu"], tr["finetuned"]["bleu"]]):
    ax.text(i, v + 0.01, f"{v:.3f}", ha="center")
plots.save(f, 23, "translation_bleu")
print("wrote figures/ch23/translation_bleu.png")

f, ax = plots.fig(5.2, 3.8)
ax.bar([0, 1], [qa["em"], qa["f1"]], color=plots.PALETTE[:2], hatch=plots.HATCH[:2])
ax.set_xticks([0, 1]); ax.set_xticklabels(["Exact match", "Token F1"])
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
for i, v in enumerate([qa["em"], qa["f1"]]):
    ax.text(i, v + 0.02, f"{v:.3f}", ha="center")
plots.save(f, 23, "qa_em_f1")
print("wrote figures/ch23/qa_em_f1.png")

print("== retrieval ==")
fr, ft, rr = V("embed-frozen"), V("embed-finetuned"), V("embed-rerank")
for name, v in (("frozen", fr), ("fine-tuned", ft), ("reranked", rr)):
    s = v["scores"]
    print(f"{name:11s}  R@1 {s['recall@1']}  R@5 {s['recall@5']}  R@10 {s['recall@10']}  "
          f"MRR {s['mrr']}  n {s['n']}")
print(f"gold in fine-tuned top-20: {rr['in_topn']}")
print(f"MiniLM params {fr['params']}")

f, ax = plots.fig(6.2, 4.0)
ks = [1, 5, 10]
x = np.arange(3); w = 0.24
ax.bar(x - w, [fr["scores"][f"recall@{k}"] for k in ks], w, color=plots.PALETTE[0],
       hatch=plots.HATCH[0], label="Frozen MiniLM")
ax.bar(x, [ft["scores"][f"recall@{k}"] for k in ks], w, color=plots.PALETTE[1],
       hatch=plots.HATCH[1], label="Fine-tuned MiniLM")
ax.bar(x + w, [rr["scores"][f"recall@{k}"] for k in ks], w, color=plots.PALETTE[2],
       hatch=plots.HATCH[2], label="Fine-tuned + bert-tiny reranker")
ax.set_xticks(x); ax.set_xticklabels(["Recall@1", "Recall@5", "Recall@10"])
ax.set_ylabel("Recall")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8)
plots.save(f, 23, "recall_at_k")
print("wrote figures/ch23/recall_at_k.png")

print("== llm-usage ==")
u = llm_usage()
print(f"backend {u.get('backend')}  model {u.get('model')}  calls {u.get('calls')}  "
      f"prompt_tokens {u.get('prompt_tokens')}  completion_tokens {u.get('completion_tokens')}")

# Re-read the scoreboard and append this chapter's rows (keyed by chapter, metric).
print("== scoreboard ==")
sb = Scoreboard()
sb.record(23, "triage_macro_f1_bert_tiny", full["bert"]["macro_f1"], "",
          "prajjwal1/bert-tiny, full 3197-note train, 400-note test")
sb.record(23, "triage_macro_f1_tfidf", full["tfidf"]["macro_f1"], "",
          "TF-IDF + logistic regression, same full split")
sb.record(23, "triage_macro_f1_rules", rules["macro_f1"], "",
          "keyword rules, 400-note test")
sb.record(23, "triage_macro_f1_grok_zeroshot", grok["zero_shot"]["macro_f1"], "",
          f"{grok['model']}, 40-note test slice, zero-shot")
sb.record(23, "triage_macro_f1_grok_3shot", grok["few_shot"]["macro_f1"], "",
          f"{grok['model']}, 40-note test slice, 3-shot")
sb.record(23, "ner_entity_f1_aligned", al["scores"]["f1"], "",
          "BERT-tiny token classification, correct subword alignment")
sb.record(23, "ner_entity_f1_misaligned", br["scores"]["f1"], "",
          "injected failure: whitespace labels zipped onto WordPiece ids")
sb.record(23, "t5_rougeL", sm["t5"]["rougeL"]["f"], "",
          f"{be['name']}, 256 train / 80 test Juniper summaries")
sb.record(23, "t5_translation_bleu", tr["finetuned"]["bleu"], "",
          "English-to-German vet phrases, 39 train / 10 test")
sb.record(23, "qa_exact_match", qa["em"], "",
          "BERT-tiny extractive QA on Juniper notes")
sb.record(23, "embed_recall_at_10_frozen", fr["scores"]["recall@10"], "",
          "frozen all-MiniLM-L6-v2, 80 queries, 400-note corpus")
sb.record(23, "embed_recall_at_10_finetuned", ft["scores"]["recall@10"], "",
          "contrastive fine-tune of all-MiniLM-L6-v2, 256 pairs")
sb.record(23, "embed_recall_at_10_reranked", rr["scores"]["recall@10"], "",
          "bert-tiny reranker over fine-tuned MiniLM top-20")
print("scoreboard rows for chapter 23 written")
