"""Chapter 4: expand a clinical abbreviation string, with and without Bahdanau attention.

Task: map a sequence of abbreviation codes to its reversed sequence, a stand-in for any
transduction where output position i depends on a distant input position. Short training on CPU."""
import torch, torch.nn as nn, torch.nn.functional as F, random
torch.manual_seed(0); random.seed(0)
V, H, L = 20, 64, 12
def batch(n=64):
    x = torch.randint(3, V, (n, L)); return x, x.flip(1)
class Seq2Seq(nn.Module):
    def __init__(self, attention):
        super().__init__(); self.att = attention
        self.emb = nn.Embedding(V, H); self.enc = nn.GRU(H, H, batch_first=True)
        self.dec = nn.GRUCell(2 * H, H); self.out = nn.Linear(2 * H, V)
        self.Wa, self.Ua, self.va = nn.Linear(H, H), nn.Linear(H, H), nn.Linear(H, 1)
    # [listing: bahdanau]
    def context(self, s, enc):
        if not self.att: return enc[:, -1]                            # the bottleneck: one vector
        e = self.va(torch.tanh(self.Wa(s)[:, None] + self.Ua(enc)))   # additive score per input position
        a = e.softmax(1)
        return (a * enc).sum(1)                                       # weighted mix of all encoder states
    # [/listing]
    def forward(self, x, y):
        enc, h = self.enc(self.emb(x)); s = h[0]; prev = torch.ones_like(y[:, 0]); logits = []
        for t in range(L):
            c = self.context(s, enc)
            s = self.dec(torch.cat([self.emb(prev), c], -1), s)
            logits.append(self.out(torch.cat([s, c], -1))); prev = y[:, t]
        return torch.stack(logits, 1)
print("== seq2seq ==")
for att in (False, True):
    m = Seq2Seq(att); opt = torch.optim.Adam(m.parameters(), 3e-3)
    for step in range(600):
        x, y = batch(); loss = F.cross_entropy(m(x, y).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        x, y = batch(512); acc = (m(x, y).argmax(-1) == y).float().mean().item()
    print(f"attention={att!s:5s}  final loss {loss.item():.3f}  token accuracy {acc:.3f}")
