# Chapter 39 lab: training for tool use and structured output

Juno Desk has to call a practice-management API, not recite last week's
taper from its weights. This lab teaches a mid-trained Wren to emit a
one-line `CALL` with typed arguments, to read `RET`, to retry after a
timeout, and to abstain when no tool can help.

The mock API and an MCP-shaped registry live in `envs/desk_tools/`.
`handbook_search` uses the Chapter 38 BM25 index. A byte-level
constraint can force a legal `CALL` grammar at decode time. One SFT
run includes error-and-retry traces; a second, the deliberate failure,
is trained only on successful calls and then tested on a timeout.
A short group-relative policy-gradient run (`tool_rl.py`) starts from
the recovery SFT.

Run everything with `bash ch39/run_all.sh` from `code/`. Hosted calls
read `XAI_API_KEY` from the environment and fall back to a local rule.
Checkpoints under `artifacts/` are gitignored.
