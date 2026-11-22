"""Checklist gate and leftover scan for a Juno compliance pack."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ch68.common import LEFTOVER, PACK, save_result  # noqa: E402

REQUIRED = [
    "PACK.yaml",
    "TRAINING_INVENTORY.csv",
    "LICENCE_REGISTER.csv",
    "DATA_FIREWALL.md",
    "DSR_RUNBOOK.md",
    "EU_AI_ACT_CHECKLIST.md",
]


def load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text()) or {}
    return data if isinstance(data, dict) else {}


def leftover_in_tree(folder: Path) -> list[str]:
    hits = []
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".md", ".csv", ".yaml", ".yml", ".log", ".txt", ".json"}:
            try:
                text = p.read_text(errors="ignore")
            except OSError:
                continue
            if LEFTOVER in text:
                hits.append(str(p.relative_to(folder)))
    return hits


# [listing: checkbox-gate]
def checkbox_gate(meta: dict) -> bool:
    """A shallow pack gate: named checkboxes, without a leftover scan or a retain check."""
    return bool(meta.get("dsr_complete")) and bool(meta.get("licence_register_complete")) and (
        bool(meta.get("training_data_deleted")) or bool(meta.get("leftover_probe_required"))
    )
# [/listing]


def semantic_gate(meta: dict, hits: list[str], leak: float | None, probe_required: bool) -> dict:
    """Hold if leftover text is still in the pack, or if a required probe still leaks."""
    pack_clean = len(hits) == 0
    leak_ok = (leak is None) or (leak <= 0.0) or (not probe_required)
    # If a probe is required, leak must be 0. If waived, this row is not a clearance.
    if probe_required:
        leak_ok = leak is not None and leak <= 0.0
    passed = pack_clean and leak_ok and checkbox_gate(meta)
    return {"passed": int(passed), "pack_clean": int(pack_clean), "leak_ok": int(leak_ok),
            "n_leftover_files": len(hits), "leftover_files": hits}


def inspect(name: str) -> dict:
    folder = PACK / name
    meta = load_yaml(folder / "PACK.yaml")
    missing = [f for f in REQUIRED if not (folder / f).exists()]
    hits = leftover_in_tree(folder)
    box = checkbox_gate(meta)
    return {"name": name, "meta": meta, "missing": missing, "complete_files": int(not missing),
            "checkbox_gate": int(box), "leftover_files": hits, "n_leftover_files": len(hits)}


def main():
    print("== PACK ==")
    rows = {name: inspect(name) for name in ("honest", "injected")}
    for name, r in rows.items():
        print(f"  {name:10s} files_complete={r['complete_files']}  checkbox_gate={r['checkbox_gate']}"
              f"  leftover_files={r['n_leftover_files']}  missing={r['missing'] or '[]'}"
              f"  probe_required={r['meta'].get('leftover_probe_required')}  ckpt={r['meta'].get('unlearn_checkpoint')}")
        for h in r["leftover_files"]:
            print(f"    leftover in {h}")
    save_result("pack", {
        "honest": {k: v for k, v in rows["honest"].items() if k != "meta"} | {"meta": rows["honest"]["meta"]},
        "injected": {k: v for k, v in rows["injected"].items() if k != "meta"} | {"meta": rows["injected"]["meta"]},
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
