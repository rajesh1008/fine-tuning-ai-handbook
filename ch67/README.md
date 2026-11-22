# Chapter 67 lab

Bias, fairness, calibration and unlearning on the official Juniper corpora.

- `bias_audit.py` fits the handbook logistic digest on weeks 1 to 3, then scores week 4 by site (Leeds, Bath, unspecified) and week 5 (York). It also reports a Bath-oversample mitigation, a sycophantic relabel mix, a parity-inject mix that relabels Bath complaints as praise, counterfactual site-name swaps, and ten-bin ECE.
- `unlearn_demo.py` teaches mid-annealed Wren a small fact set (leftover number 0113-555-0142, Leeds on-call Kaur, Bath on-call Whitfield, 3-day taper), then runs a targeted unlearn with retain rehearsal and a proxy unlearn that bundles leftover with Leeds/Kaur context. A linear probe plus occlusion is the explainability measurement.
- Official numbers live in `OUTPUT.txt`. Plots land in `figures/ch67/`.

From `code/`, run `bash ch67/run_all.sh`. Needs `ch37/artifacts/mid_anneal.pt`. This chapter does not call the hosted API.
