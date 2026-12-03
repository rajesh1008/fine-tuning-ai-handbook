# Definitive Mastery Edition — Companion Repository Expansion

This public repository (`https://github.com/rajesh1008/fine-tuning-ai-handbook`) is the single authoritative companion repository for **The Fine-Tuning and Post-Training AI Handbook (Definitive Mastery Edition)** by Rajesh Ranjan Mahapatra.

## Preservation & Defect-Correction Policy

- **Historical experiments preserved untouched:** Original chapter scripts (`ch01/`–`ch73/`) and recorded `OUTPUT.txt` logs are preserved verbatim so historical results remain independently reproducible.
- **Separately identified corrected implementations:** Where the Definitive Mastery technical audit identifies mathematical or implementation defects in historical teaching snippets, corrected implementations live under `corrected-implementations/` alongside automated numerical verification tests under `tests/`.
- **Evidence labels:** Every new laboratory records its evidence category explicitly (`Actually executed experiment`, `Executed synthetic demonstration`, `Published experimental result`, `Analytical estimate`, `Hypothetical illustrative example`, or `Unexecuted reference configuration`).

## Synchronised Mastery Edition Laboratories (R120–R122)

| Checkpoint | Source Ch. | Path | Description & Verification |
|---|---|---|---|
| C026R120 | Ch. 1 | `ch01/decision_gate/decision_gate.py` | Accepted-unit economics & break-even sensitivity (stdlib; 3 assertions passed; equal-cost volume = 92,322) |
| C026R121 | Ch. 2 | `ch02/paired_gate.py` | Paired, group-resampled bootstrap release gate (stdlib; 90 groups, 270 rows, 2,000 draws; 4 assertions passed) |
| C026R122 | Ch. 3 | `ch03/mastery_foundations_lab.py` | ERM/MLE/MAP exact gradient & Hessian check (`2.04e-10` / `6.44e-11`), SGNS duplicate-target audit & Levy–Goldberg shifted-PMI correlation (`r = 0.6639`), normalised bigram LM & Gibbs' inequality (`2.22e-16`), two-way dev-fitted temperature scaling (NB `T = 2.514`, L2 LogReg `T = 0.442`), Hoeffding vs. bootstrap bounds, and Unicode NFC / Devanagari / Welsh / clause-bounded negation audit |
| C026R122 | Ch. 3 | `corrected-implementations/ch03_corrected.py` | Corrected SGNS (`np.add.at`), strictly normalised `NormalisedBigramLM` with `<unk>`, Unicode NFC combining-mark tokeniser, and clause-bounded negation scoping |
| C026R122 | Ch. 3 | `tests/test_ch03_mastery.py` | Automated `pytest` verification suite (6/6 passed) |
| C026R123 | Ch. 4 + Global | `ch04/mastery_optimisation_lab.py` | Xavier vs. Kaiming 20-layer ReLU check, 2-layer MLP backprop check (`1.85e-10`), AdamW vs. L2-Adam (`1.000×` vs. `25,365×`), McCandlish gradient noise scale (`156.5 → 787.6`), BF16/FP16 swamping & FP16 loss scaling |
| C026R123 | Ch. 4 | `corrected-implementations/ch04_corrected.py` | Deterministic `blake2b` feature hashing (fixes `PYTHONHASHSEED` non-determinism), exact IEEE-754 BF16 rounding, decoupled AdamW vs. coupled L2-Adam step functions |
| C026R123 | Ch. 4 | `tests/test_ch04_mastery.py` | Automated `pytest` verification suite (5/5 passed) |

## Running the Mastery Verification Suite

```bash
python ch01/decision_gate/decision_gate.py
python ch02/paired_gate.py
python ch03/mastery_foundations_lab.py
python ch04/mastery_optimisation_lab.py
pytest -v tests/
```
