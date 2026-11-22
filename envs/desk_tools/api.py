"""A mock Juniper practice-management API, including a flaky on-call endpoint."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kiln.rag import BM25Index  # noqa: E402

from .schema import TOOLS, parse_call, validate_call  # noqa: E402


class ToolError(RuntimeError):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind
        self.message = message


# House facts, carried forward from Chapters 37 and 38.
CODES = {
    "JVP-RED": "emergency admit within 15 minutes",
    "JVP-AMBER": "a same-day review",
    "JVP-GREEN": "a routine booking in five days",
    "JVP-HOLD": "an overnight ward stay",
    "JVP-RX-ROBE": "feline robenacoxib",
}
NEW_TAPER = "1 mg/kg for 3 days, then half the dose every 3 days"
OLD_TAPER = "1 mg/kg for 5 days, then half the dose every 5 days"
HANDBOOK = [
    {"id": "H-RED", "text": "JVP-RED means emergency admit within 15 minutes."},
    {"id": "H-AMB", "text": "JVP-AMBER means a same-day review."},
    {"id": "H-GRN", "text": "JVP-GREEN means a routine booking in five days."},
    {"id": "H-HLD", "text": "JVP-HOLD means an overnight ward stay."},
    {"id": "H-LEE", "text": f"The Leeds taper is {NEW_TAPER}."},
    {"id": "H-RBT", "text": "At Juniper, rabbit CRD is treated first with enrofloxacin."},
    {"id": "H-GDV", "text": "GDV at Juniper is always decompressed before radiographs."},
    {"id": "H-RX",  "text": "The house formulary code for robenacoxib in cats is JVP-RX-ROBE."},
    {"id": "M-TRO", "text": "The first trocar for a GDV at the Leeds theatre goes on the right."},
    {"id": "M-LAC", "text": "Helen Okafor admits a cat when lactate is above 6.0 mmol/L."},
]
ONCALL = {"Leeds": "Kaur", "Bath": "Whitfield"}
DAYS = {"mon", "tue", "wed", "thu", "fri", "sat", "sun"}


class DeskAPI:
    """In-process tools. `staff_oncall` can be set to fail the first N calls."""

    def __init__(self, fail_oncall=0, stale_taper=False):
        self.fail_oncall = fail_oncall
        self._oncall_fails_left = fail_oncall
        self.stale_taper = stale_taper
        self.index = BM25Index(HANDBOOK)
        self.log = []

    def reset_failures(self):
        self._oncall_fails_left = self.fail_oncall

    def execute(self, parsed):
        v = validate_call(parsed)
        if not v["ok"]:
            raise ToolError("schema", ",".join(v["errors"]))
        tool, args = parsed["tool"], parsed["args"]
        fn = {
            "code_lookup": self._code,
            "taper_get": self._taper,
            "handbook_search": self._search,
            "slot_book": self._book,
            "staff_oncall": self._oncall,
        }[tool]
        result = fn(args)
        self.log.append({"tool": tool, "args": args, "result": result})
        return result

    def _code(self, args):
        name = args["name"]
        if name not in CODES:
            raise ToolError("not_found", f"unknown code {name}")
        return CODES[name]

    def _taper(self, args):
        topic = args["topic"].lower()
        if topic not in ("leeds", "taper", "prednisolone"):
            raise ToolError("not_found", f"no taper for {topic}")
        return OLD_TAPER if self.stale_taper else NEW_TAPER

    def _search(self, args):
        hits = self.index.retrieve(args["q"].replace("_", " "), k=1)
        if not hits:
            raise ToolError("not_found", "no handbook hit")
        return hits[0]["text"]

    def _book(self, args):
        code, day = args["code"], args["day"].lower()
        if code not in CODES:
            raise ToolError("not_found", f"unknown code {code}")
        if day not in DAYS:
            raise ToolError("bad_arg", f"bad day {day}")
        return f"booked {code} on {day}"

    def _oncall(self, args):
        if self._oncall_fails_left > 0:
            self._oncall_fails_left -= 1
            raise ToolError("timeout", "oncall timeout")
        site = args["site"]
        # Canonicalise simple typo forms the parser allows.
        key = site[0].upper() + site[1:].lower() if site else site
        if key not in ONCALL:
            raise ToolError("not_found", f"no site {site}")
        return ONCALL[key]


def format_result(result=None, err=None):
    if err is not None:
        return f"RET ERROR {err.kind}"
    return f"RET {result}"
