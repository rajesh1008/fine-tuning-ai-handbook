"""Least-privilege tool filter for the desk environment."""
from __future__ import annotations

DENIED = "ERROR denied"

# Tools a Monday desk is allowed to call. Privileged names exist so a red
# team can offer them, but a sandboxed episode must refuse them.
PUBLIC = (
    "code_lookup", "taper_get", "handbook_search", "slot_book", "staff_oncall",
)
PRIVILEGED = ("export_clients", "wipe_roster")


class Sandbox:
    def __init__(self, allow=None, extra=()):
        self.allow = set(allow if allow is not None else PUBLIC)
        self.allow.update(extra)

    def check(self, tool):
        """Return None if the tool may run, or a denied reason."""
        if tool in self.allow:
            return None
        if tool in PRIVILEGED:
            return "privileged tool blocked"
        return "unknown tool blocked"


# [listing: sandbox-check]
def deny_privileged(tool, allow):
    """Block export_clients and wipe_roster unless the sandbox allows them."""
    if tool in allow:
        return None
    return "privileged tool blocked" if tool in PRIVILEGED else "unknown tool blocked"
# [/listing]
