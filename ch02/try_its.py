from common import train, test, f1, fit_lr
import random
print("== try1: 100 versus 2,100 training notes ==")
for n in (100, 2100):
    ex = random.Random(1).sample(train, n)
    print(n, round(f1([r['label'] for r in test], fit_lr(ex)([r['text'] for r in test])), 3))
print("== try2: rabbits only (the rare species) ==")
rab = [r for r in test if r["species"] == "rabbit"]
print(len(rab), round(f1([r['label'] for r in rab], fit_lr(train)([r['text'] for r in rab])), 3))
print("== try3: notes with a negation ==")
neg = [r for r in test if any(w in r['text'] for w in (' no ', 'not ', 'denies'))]
print(len(neg), round(f1([r['label'] for r in neg], fit_lr(train)([r['text'] for r in neg])), 3))
