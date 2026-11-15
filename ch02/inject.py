"""Failure injection: score the trained rung on its own training notes."""
from common import train, test, f1, fit_lr
# [listing: inject]
predict = fit_lr(train)
on_train = f1([r["label"] for r in train], predict([r["text"] for r in train]))
on_test = f1([r["label"] for r in test], predict([r["text"] for r in test]))
print("== inject ==")
print(f"macro-F1 on training notes {on_train:.3f}   on held-out notes {on_test:.3f}   gap {on_train - on_test:+.3f}")
# [/listing]
