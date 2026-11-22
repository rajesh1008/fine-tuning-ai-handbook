"""Profile ONNX Runtime sessions and turn the JSON into operator breakdowns."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ch56.common as C
from kiln.onnx import make_session, run_copy, time_runs
from kiln.onnx.profile import load_profile, summarise_profile

FP32 = C.FP32_ONNX


def _profile_level(level, seq, repeats, log):
    rng = np.random.default_rng(2)
    ids = rng.integers(0, 1000, size=(1, seq), dtype=np.int64)
    mask = np.ones_like(ids)
    sess = make_session(FP32, level=level, threads=C.THREADS, enable_profiling=True)
    run_copy(sess, ids, mask)
    for _ in range(repeats):
        run_copy(sess, ids, mask)
    path = sess.end_profiling()
    events = load_profile(path)
    summary = summarise_profile(events)
    by = summary["by_op"]
    top = sorted(by.items(), key=lambda kv: -kv[1])[:12]
    log(f"profile {level}  seq {seq}  events {summary['n_events']}  total_us {summary['total_us']:.0f}  file {path}")
    log("top ops  " + "  ".join(f"{k} {v:.0f}us" for k, v in top))
    dest = C.ART / f"profile_{level}_s{seq}.json"
    src = Path(path)
    if src.exists():
        dest.write_bytes(src.read_bytes())
        src.unlink(missing_ok=True)
    summary["path"] = str(dest)
    summary["level"] = level
    summary["seq"] = seq
    summary["top"] = top
    C.drop(sess)
    return summary


def main():
    C.cached("profile-disable", lambda log: _profile_level("DISABLE", 64, 20, log))
    C.cached("profile-all", lambda log: _profile_level("ALL", 64, 20, log))
    C.cached("profile-all-s128", lambda log: _profile_level("ALL", 128, 12, log))
    C.cached("latency-vs-seq", _latency_vs_seq)


def _latency_vs_seq(log):
    sess = make_session(FP32, level="ALL", threads=C.THREADS)
    rng = np.random.default_rng(3)
    rows = []
    for seq in (16, 32, 64, 128, 192):
        ids = rng.integers(0, 1000, size=(1, seq), dtype=np.int64)
        mask = np.ones_like(ids)
        stats = time_runs(lambda ids=ids, mask=mask: run_copy(sess, ids, mask), warmup=6, repeats=20)
        log(f"latency seq {seq}  mean_s {stats['mean']:.5f}  min_s {stats['min']:.5f}")
        rows.append({"seq": seq, **stats})
    C.drop(sess)
    return rows


if __name__ == "__main__":
    main()
