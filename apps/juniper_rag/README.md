# Juno Lookup (`apps/juniper_rag`)

A small in-process protocol search for Juniper: a BM25 index, a hybrid
fusion with the graph in `apps/graphrag_demo`, an extractive reader, a
leftover-number gate, and a two-level memory. The agent loop is in
`agent.py`. Chapter 63 is the lab that measures it.

The leftover number `0113-555-0142` is a fictional 555-style probe, not a
real client line.
