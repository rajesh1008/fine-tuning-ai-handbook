"""The Juno scoreboard: one JSON file every chapter appends to.

Each row is (chapter, metric, value, unit, note). Rows are keyed by
(chapter, metric) so re-running a lab overwrites rather than duplicates.
"""
import json
from . import ROOT
PATH = ROOT / "scoreboard.json"

class Scoreboard:
    def __init__(self, path=PATH):
        self.path = path
        self.rows = json.loads(path.read_text()) if path.exists() else []

    def record(self, chapter, metric, value, unit="", note=""):
        self.rows = [r for r in self.rows if (r["chapter"], r["metric"]) != (chapter, metric)]
        self.rows.append(dict(chapter=chapter, metric=metric, value=value, unit=unit, note=note))
        self.rows.sort(key=lambda r: (r["chapter"], r["metric"]))
        self.path.write_text(json.dumps(self.rows, indent=1))

    def table(self, upto=None):
        out = ["ch | metric | value | unit | note", "---|---|---|---|---"]
        for r in self.rows:
            if upto is None or r["chapter"] <= upto:
                v = f"{r['value']:.4g}" if isinstance(r["value"], float) else r["value"]
                out.append(f"{r['chapter']:02d} | {r['metric']} | {v} | {r['unit']} | {r['note']}")
        return "\n".join(out)
