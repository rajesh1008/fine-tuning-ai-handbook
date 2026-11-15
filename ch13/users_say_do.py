"""What users say versus what they do: thumbs-up rate against a behavioural outcome."""
import numpy as np
r = np.random.default_rng(13)
N = 20000
print("== say-do ==")
# [listing: say-do]
def simulate(friendly, resolve):
    """friendly: how pleasant replies feel; resolve: P(the problem is sorted without a call-back)."""
    resolved = r.random(N) < resolve
    like = np.clip(0.35 + 0.4 * friendly + 0.25 * resolved, 0, 1)
    rated = r.random(N) < 0.08 + 0.10 * friendly            # pleasant chats get rated more often
    thumbs = rated & (r.random(N) < like)
    return dict(rated=rated.mean(), thumbs_up_rate=thumbs.sum() / rated.sum(), callback=1 - resolved.mean())
# [/listing]
for name, fr, rs in [("v1 terse", 0.3, 0.66), ("v2 friendly", 0.9, 0.61)]:
    s = simulate(fr, rs)
    print(f"{name:11s} rated {s['rated']:.1%} of chats  thumbs-up {s['thumbs_up_rate']:.1%}  call-back rate {s['callback']:.1%}")
