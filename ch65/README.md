# Chapter 65. Evaluating post-trained models in depth

In-domain, shadow, canary and hidden boards, paired statistics, pass@k and
pass@(k,T), and a release gate that can be fooled by a leaked hidden board.

```
bash ch65/run_all.sh
```

Official numbers are in `ch65/OUTPUT.txt`. The xAI key, if present, is read
from the environment and is never printed. USD is recorded only when the API
returns a cost field. Figures land in `figures/ch65/`.
