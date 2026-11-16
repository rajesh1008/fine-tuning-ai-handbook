"""Learning-rate sweep on Juno Scribe: five peak rates, cosine schedule, six warm-up steps."""
from common import *

# [listing: sweep]
RATES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
for lr in RATES:
    tag = f"lr_{lr:.0e}".replace("+0", "").replace("+", "").replace("-0", "-")
    print(f"== {tag} ==")
    cached(tag, lambda log, lr=lr: run(log, lr=lr))
# [/listing]
