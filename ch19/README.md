# Chapter 19: QLoRA, DoRA and the PEFT family

The lab implements NF4 quantisation and double quantisation from scratch, trains
QLoRA / DoRA / IA3 / prompt / prefix / LISA / GaLore / Spectrum on Juno Scribe
(EleutherAI/pythia-14m, the same 60-step recipe as Chapters 16–18), measures
memory against quality, and prints a back-of-envelope for a 70B model on a
laptop. bitsandbytes is not used: this box has no CUDA GPU, and the
implementation lives in `kiln.peft.qlora`. The LoRA learning rate is
$3\times10^{-3}$; full-weight methods (LISA, Spectrum, GaLore, full SFT) use
$3\times10^{-4}$.

| Script | What it does |
|---|---|
| `check_nf4.py` | NF4 codebook, round-trip error, double quant, a gradient check, bitsandbytes availability, a paged-AdamW demo |
| `peft_bakeoff.py` | full SFT, LoRA, QLoRA, DoRA, QDoRA, IA3, prompt tuning, prefix tuning, LISA, Spectrum, GaLore |
| `envelope.py` | 70B training-memory envelope and whether it fits on 16–80 GiB devices |
| `inject.py` | failure injection: double-quant scales used as raw int8 values |
| `try_its.py` | uniform INT4 instead of NF4, and NF4 without double quantisation |
| `report.py` | comparison tables, figures, scoreboard rows |

The quantiser and the QLoRA / DoRA / IA3 layers live in `kiln/peft/qlora.py`.
Run `./run_all.sh` from this folder's parent. Each run is cached in
`results.json`; delete a key to rerun it. No API key is required.
