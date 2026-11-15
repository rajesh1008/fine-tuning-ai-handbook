"""Chapter 4 lab: a one-hidden-layer triage classifier in PyTorch on hashed bag-of-words, with the full loop visible."""
import torch, torch.nn.functional as F
from kiln.text import tokenise, negation_scope
from kiln.juniper import load, LABELS
from sklearn.metrics import f1_score
torch.manual_seed(0)
tr, te = load("train"), load("test")
def feats(rows, D=2048):
    X = torch.zeros(len(rows), D)
    for i, r in enumerate(rows):
        toks = negation_scope(tokenise(r["text"]))
        for w in toks + [a + "_" + b for a, b in zip(toks, toks[1:])]: X[i, hash(w) % D] += 1
    return X, torch.tensor([LABELS.index(r["label"]) for r in rows])
Xtr, ytr = feats(tr); Xte, yte = feats(te)
print("== lab ==")
# [listing: loop]
model = torch.nn.Sequential(torch.nn.Linear(2048, 64), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(64, 3))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
for epoch in range(12):
    model.train()
    for i in torch.randperm(len(Xtr)).split(64):
        loss = F.cross_entropy(model(Xtr[i]), ytr[i])
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    if epoch % 4 == 3:
        with torch.no_grad(): pred = model(Xte).argmax(1)
        print(f"epoch {epoch+1:2d}  train loss {loss.item():.3f}  test macro-F1 {f1_score(yte, pred, average='macro'):.3f}")
# [/listing]
# [listing: recall]
from sklearn.metrics import recall_score
with torch.no_grad(): pred = model(Xte).argmax(1)
em = LABELS.index("emergency")
print("== mlp-final ==")
print(f"macro-F1 {f1_score(yte, pred, average='macro'):.3f}   emergency recall {recall_score(yte == em, pred == em):.3f}")
# [/listing]
from sklearn.svm import LinearSVC
svm = LinearSVC(C=0.5).fit(Xtr.numpy(), ytr.numpy()); sp = torch.tensor(svm.predict(Xte.numpy()))
print(f"same features, linear SVM: macro-F1 {f1_score(yte, sp, average='macro'):.3f}   emergency recall {recall_score(yte == em, sp == em):.3f}")
from kiln.scoreboard import Scoreboard
Scoreboard().record(4, "triage_macro_f1_mlp", round(f1_score(yte, pred, average='macro'), 3), "", "2-layer MLP on hashed uni+bigrams with negation scope")
Scoreboard().record(4, "triage_emergency_recall_mlp", round(recall_score(yte == em, pred == em), 3), "", "bar is 0.95")
