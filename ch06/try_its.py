import pickle
from kiln.bpe import BPE
from kiln.corpus import notes_text
text = notes_text(6000, seed=5)
print("== try1: merges versus tokens per note ==")
for n in (50, 200, 800):
    b = BPE().train(text, n); s = notes_text(50, 3)
    print(n, round(len(b.encode(s)) / 50, 1))
print("== try2: a word never seen in training ==")
b = pickle.load(open("/tmp/bpe_ch06.pkl", "rb"))
print(b.pieces(" mirtazapine"), b.pieces(" fluralaner"))
print("== try3: capitalisation ==")
print(b.pieces(" Meloxicam"), b.pieces(" meloxicam"), b.pieces(" MELOXICAM"))
