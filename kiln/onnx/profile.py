"""Parse an ONNX Runtime JSON profile into per-operator times."""
import json
from pathlib import Path


def load_profile(path):
    return json.loads(Path(path).read_text())


# [listing: profile-parse]
def summarise_profile(events):
    """Sum durations (microseconds) for Node events, grouped by operator type."""
    by_op, total = {}, 0.0
    for e in events:
        dur = float(e.get("dur") or 0)
        args = e.get("args") or {}
        op = args.get("op_name") or str(e.get("name") or "unknown")
        if dur <= 0 or (e.get("cat") not in ("Node", "node") and "_kernel" not in op):
            continue
        op = args.get("op_name") or op.split("_")[0]
        by_op[op] = by_op.get(op, 0.0) + dur
        total += dur
    return {"by_op": by_op, "total_us": total, "n_events": len(events)}
# [/listing]
