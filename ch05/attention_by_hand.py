"""Chapter 5: scaled dot-product attention on a five-token sentence, every number printed."""
import numpy as np
np.set_printoptions(precision=2, suppress=True)
toks = ["dog", "ate", "the", "chocolate", "bar"]
# [listing: qkv]
X = np.array([[1.0, 0.0, 0.2, 0.0],    # dog
              [0.0, 1.0, 0.0, 0.3],    # ate
              [0.1, 0.1, 0.1, 0.1],    # the
              [0.9, 0.0, 1.0, 0.0],    # chocolate
              [0.0, 0.2, 0.9, 0.1]])   # bar
rng = np.random.default_rng(0)
Wq, Wk, Wv = (rng.normal(0, 0.8, (4, 4)) for _ in range(3))
Q, K, V = X @ Wq, X @ Wk, X @ Wv
# [/listing]
# [listing: scores]
S = Q @ K.T / np.sqrt(4)
mask = np.triu(np.ones((5, 5), bool), 1)
S[mask] = -np.inf                       # a decoder may not look ahead
A = np.exp(S - S.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
out = A @ V
print("== weights ==")
print("rows = query token, columns = key token")
for t, row in zip(toks, A): print(f"{t:10s}", row)
# [/listing]
print("== output ==")
print("output for 'bar':", out[4])
print("row sums:", A.sum(1))
