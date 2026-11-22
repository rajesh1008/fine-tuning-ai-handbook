# Chapter 40 lab: a multi-turn Juno Desk environment

An in-process, OpenEnv-shaped desk (`envs/desk_env/`) wraps the Chapter 39
practice-management API with `reset` / `step`, a sandbox, and outcome
verifiers. Wren starts from the Chapter 39 `tool_sft` checkpoint. The lab
measures zero-shot transfer (no retries, unread returns), trains a
multi-turn agent, ablates memory, compares outcome and action/format
rewards, red-teams privileged tools, and reports pass@(k, T).

Run, from `code/`:

    bash ch40/run_all.sh
