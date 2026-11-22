# Chapter 63. Juno Lookup lab

End-to-end protocol search: a BM25 index, a hand-authored graph, a hybrid
retriever, an extractive reader, a leftover-number gate, an agent loop, and
short- and long-term memory. The injected failure is a rumour-mill memory
that stores a client's five-day taper and later answers from that memory.

```
. /home/box/.secrets/xai.env   # if present; the key is never printed
code/.venv/bin/python ch63/run_modes.py
code/.venv/bin/python ch63/hosted_lookup.py
code/.venv/bin/python ch63/inject.py
code/.venv/bin/python ch63/try_its.py
code/.venv/bin/python ch63/wren_reader.py
code/.venv/bin/python ch63/report.py
```

Or `bash ch63/run_all.sh`. Official numbers live in `OUTPUT.txt`.
The leftover number `0113-555-0142` is a fictional 555-style probe.
