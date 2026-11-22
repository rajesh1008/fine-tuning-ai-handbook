"""Serving primitives used by Chapter 57 (re-exported from serve.scratch_server)."""
from serve.scratch_server.paging import BlockPool
from serve.scratch_server.engine import ScratchEngine, generate_kv, generate_no_kv, prefill
from serve.scratch_server.scheduler import admit, run_continuous, run_static, summarise
from serve.scratch_server.app import build_app
