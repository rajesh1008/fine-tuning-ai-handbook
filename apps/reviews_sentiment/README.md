# Juno Digest sentiment

Frozen Juniper client reviews (weeks 1–4 train, week 5 held out) and
social-media-style posts. A TF-IDF logistic classifier and a small
from-scratch transformer encoder. The injected failure flips every negative
training label to positive.

```
PYTHONPATH=. python -c "from apps.reviews_sentiment.data import train_reviews; print(len(train_reviews()))"
```
