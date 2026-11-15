"""Chapter 4 extras: initialisation scale, a numerical gradient check, seeds, and moving the emergency threshold."""
import math, random, torch, torch.nn.functional as F, numpy as np
from sklearn.metrics import f1_score, recall_score
from kiln.autograd import Value
from kiln.text import tokenise, negation_scope
from kiln.juniper import load, LABELS
# [listing: init]
print("== init ==")
torch.manual_seed(0); x0 = torch.randn(512, 256)
for name, std in [("std 0.01", lambda n: 0.01), ("std 1.0", lambda n: 1.0), ("Xavier 1/sqrt(n)", lambda n: 1 / math.sqrt(n))]:
    x, out = x0, []
    for layer in range(20):
        x = torch.tanh(x @ (torch.randn(256, 256) * std(256)))
        if layer in (0, 4, 9, 19): out.append(f"{x.std():.3g}")
    print(f"{name:17s} activation std after layers 1/5/10/20: {' / '.join(out)}")
# [/listing]
# [listing: gradcheck]
random.seed(1)
ws = [Value(random.uniform(-1, 1)) for _ in range(3)]
def loss_of(vals):
    a, b, c = vals; return ((a * b + c).tanh() - 0.5) ** 2 + (a * c).exp() * 0.1
L = loss_of(ws); L.backward(); eps = 1e-5; worst = 0.0
for i, w in enumerate(ws):
    up = [Value(v.data + (eps if j == i else 0)) for j, v in enumerate(ws)]
    dn = [Value(v.data - (eps if j == i else 0)) for j, v in enumerate(ws)]
    num = (loss_of(up).data - loss_of(dn).data) / (2 * eps); worst = max(worst, abs(num - w.grad))
print("== gradcheck ==")
print(f"autograd {[round(w.grad, 6) for w in ws]}   largest |numerical - autograd| {worst:.2e}")
# [/listing]
tr, te = load("train"), load("test")
def feats(rows, D=2048):
    X = torch.zeros(len(rows), D)
    for i, r in enumerate(rows):
        toks = negation_scope(tokenise(r["text"]))
        for w in toks + [a + "_" + b for a, b in zip(toks, toks[1:])]: X[i, hash(w) % D] += 1
    return X, torch.tensor([LABELS.index(r["label"]) for r in rows])
Xtr, ytr = feats(tr); Xte, yte = feats(te); em = LABELS.index("emergency")
def train(seed):
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(2048, 64), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(64, 3))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)
    for _ in range(12):
        m.train()
        for i in torch.randperm(len(Xtr)).split(64):
            loss = F.cross_entropy(m(Xtr[i]), ytr[i]); opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()
# [listing: seeds]
print("== seeds ==")
res = []
for s in range(5):
    m = train(s)
    with torch.no_grad(): p = m(Xte).argmax(1)
    res.append((f1_score(yte, p, average="macro"), recall_score(yte == em, p == em)))
f, r = np.array(res).T
print(f"5 seeds: macro-F1 {f.mean():.3f} +/- {f.std():.3f} (min {f.min():.3f}, max {f.max():.3f});  emergency recall {r.mean():.3f} +/- {r.std():.3f}")
# [/listing]
# [listing: threshold]
dv = load("dev"); Xdv, ydv = feats(dv)
m = train(0)
with torch.no_grad(): pdv, pte = m(Xdv).softmax(1), m(Xte).softmax(1)
def apply(prob, t):
    pred = prob.argmax(1).clone(); pred[prob[:, em] >= t] = em; return pred
print("== threshold ==")
print("chosen on the 450-note dev split:")
for t in (0.5, 0.3, 0.2, 0.1, 0.05):
    p = apply(pdv, t)
    print(f"  p(emergency) >= {t:<4}: dev emergency recall {recall_score(ydv == em, p == em):.3f}  dev macro-F1 {f1_score(ydv, p, average='macro'):.3f}")
t = max(t for t in (0.5, 0.3, 0.2, 0.1, 0.05) if recall_score(ydv == em, apply(pdv, t) == em) >= 0.95)
p = apply(pte, t)
print(f"chosen threshold {t}; on the untouched test split: emergency recall {recall_score(yte == em, p == em):.3f}  "
      f"macro-F1 {f1_score(yte, p, average='macro'):.3f}  false emergencies {int(((p == em) & (yte != em)).sum())}/450")
# [/listing]
# [listing: calibration]
def ece(prob, y, bins=10):
    conf, pred = prob.max(1); correct = (pred == y).float(); e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        inb = (conf > lo) & (conf <= lo + 1 / bins)
        if inb.any(): e += inb.float().mean() * abs(conf[inb].mean() - correct[inb].mean())
    return float(e)
with torch.no_grad(): ldv, lte = m(Xdv), m(Xte)
best_T = min(np.arange(0.5, 3.01, 0.1), key=lambda T: F.cross_entropy(ldv / T, ydv).item())
print("== calibration ==")
print(f"test expected calibration error: raw {ece(lte.softmax(1), yte):.3f}   temperature {best_T:.1f} (fitted on dev) {ece((lte / best_T).softmax(1), yte):.3f}")
print(f"mean confidence raw {lte.softmax(1).max(1)[0].mean():.3f}   scaled {(lte / best_T).softmax(1).max(1)[0].mean():.3f}   test accuracy {(lte.argmax(1) == yte).float().mean():.3f}")
# [/listing]
# [listing: dropout]
print("== dropout ==")
for pdrop in (0.0, 0.2, 0.5):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(2048, 64), torch.nn.ReLU(), torch.nn.Dropout(pdrop), torch.nn.Linear(64, 3))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.0)
    for _ in range(30):
        net.train()
        for i in torch.randperm(len(Xtr)).split(64):
            loss = F.cross_entropy(net(Xtr[i]), ytr[i]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        ftr = f1_score(ytr, net(Xtr).argmax(1), average="macro"); fte = f1_score(yte, net(Xte).argmax(1), average="macro")
    print(f"dropout {pdrop:.1f}, 30 epochs: train macro-F1 {ftr:.3f}   test {fte:.3f}   gap {ftr - fte:+.3f}")
# [/listing]
# [listing: logsumexp]
print("== logsumexp ==")
z = torch.tensor([1000.0, 999.0, 990.0])
naive = torch.exp(z) / torch.exp(z).sum()
stable = torch.exp(z - z.max()) / torch.exp(z - z.max()).sum()
print(f"naive softmax {naive.tolist()}   shifted softmax {[round(v, 6) for v in stable.tolist()]}")
for dt in (torch.float32, torch.float16, torch.bfloat16):
    one = torch.tensor(1.0, dtype=dt)
    print(f"{str(dt):15s} 1 + 1e-3 = {float(one + 1e-3):.6f}   1 + 1e-4 = {float(one + 1e-4):.6f}   largest finite {float(torch.finfo(dt).max):.3g}")
# [/listing]
# [listing: lrsweep]
print("== lrsweep ==")
for lr in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(2048, 64), torch.nn.ReLU(), torch.nn.Linear(64, 3))
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    for _ in range(3):
        for i in torch.randperm(len(Xtr)).split(64):
            loss = F.cross_entropy(net(Xtr[i]), ytr[i]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): l = F.cross_entropy(net(Xdv), ydv).item()
    print(f"AdamW lr {lr:<7g} after 3 epochs: dev loss {l:.3f}" + ("   (diverged)" if not math.isfinite(l) or l > 5 else ""))
# [/listing]
