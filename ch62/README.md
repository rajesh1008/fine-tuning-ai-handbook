# Chapter 62. Conversational assistants

Juno Reception, a compact front-desk assistant for Juniper Veterinary Partners.

The application library lives in `apps/frontdesk_chat/`. This folder trains a
771,200-parameter mid-annealed Wren on short front-desk seeds, rolls two
20-turn scripts, compares a hosted Grok persona (with a local fallback), and
injects a sycophantic training set that agrees with a stale five-day taper.

Run from `code/`:

    bash ch62/run_all.sh

Requires the mid-annealed checkpoint at `ch37/artifacts/mid_anneal.pt`. Hosted
calls use `XAI_API_KEY` when set, are cached in `cache_grok.json`, and fall
back to a deterministic local rule assistant otherwise. The key is never
written to disk by this lab.
