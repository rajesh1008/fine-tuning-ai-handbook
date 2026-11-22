# Chapter 52. Domain models for code and science

A CPU-only teaching lab. A tiny character-level transformer writes
integer Python functions that are graded by execution, then the same
body is trained on short antibody-motif sequences and toy CIF files.
No CodeGen, CodeLlama, ESM, or production crystal-language weights
are loaded.

```bash
# from the code/ directory
./ch52/run_all.sh
```

`OUTPUT.txt` is the official record. The injected failure fine-tunes
the code model with a syntax-only reward, so the parse rate can rise
while hidden-test pass@k stays flat or falls.
