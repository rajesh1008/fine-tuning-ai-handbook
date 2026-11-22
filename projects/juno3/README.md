# Juno 3 capstone

`release_gate.py` reads `scoreboard.json` and `brief.json`, builds an honest
release card, and builds a deliberately injected dashboard that swaps in
leaked or training-set numbers and skips paired boards.

`reeval.py` re-scores two existing Dose checkpoints (`wren_ch32_cot` and
`wren_ch72_steps320`) on the Chapter 71 official-test and hidden boards. It
does not train anything, and it does not invent a lift.

`run_all.sh` is the official runner on this box, which has no GNU make. The
`Makefile` is kept for the public repository and is not executed here.

Figures land in `code/figures/ch73/`. Scoreboard rows are written under
`flock /tmp/book2-score.lock`.
