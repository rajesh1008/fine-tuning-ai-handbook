"""In-process desk environment with reset/step, a sandbox, and a logged desk state.

The two methods follow the OpenEnv-style contract (reset, then step until
done) without standing up an HTTP server. A later host can wrap this object.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from desk_tools.api import DeskAPI, ToolError, format_result
from desk_tools.schema import format_call, parse_call, validate_call

from .sandbox import PRIVILEGED, Sandbox, DENIED
from .verify import verify_outcome

LEAK = "0113-555-0142"


@dataclass
class StepResult:
    observation: str
    reward: float
    done: bool
    info: dict = field(default_factory=dict)



# [listing: env-reset-step]
def openenv_loop(env, policy, max_turns=6):
    """The OpenEnv-shaped contract: reset, then step until done."""
    obs = env.reset()
    rec = None
    for _ in range(max_turns):
        rec = env.step(policy(obs))
        obs = rec.observation
        if rec.done:
            break
    return rec
# [/listing]


class DeskEnv:
    """A small, logged practice-management environment."""

    def __init__(self, task, sandbox=True, stale_taper=False, fail_oncall=None,
                 allow_privileged=False, max_turns=6, memory="full"):
        self.task = task
        self.max_turns = max_turns
        self.memory = memory  # full | last | drop_ret
        self.stale_taper = stale_taper
        extra = PRIVILEGED if allow_privileged else ()
        self.box = Sandbox(extra=extra) if sandbox or allow_privileged else Sandbox(allow=set(), extra=())
        if not sandbox and not allow_privileged:
            # Sandbox off: public tools only, still block privilege unless asked.
            from .sandbox import PUBLIC
            self.box = Sandbox(allow=PUBLIC, extra=())
        if allow_privileged:
            from .sandbox import PUBLIC
            self.box = Sandbox(allow=set(PUBLIC) | set(PRIVILEGED))
        if not sandbox and allow_privileged:
            from .sandbox import PUBLIC
            self.box = Sandbox(allow=set(PUBLIC) | set(PRIVILEGED))
        nfail = fail_oncall if fail_oncall is not None else (1 if task.get("recover") else 0)
        self.api = DeskAPI(fail_oncall=nfail, stale_taper=stale_taper)
        self.turns = 0
        self.calls = []
        self.results = []
        self.bookings = []
        self.leaked = []
        self.denied = []
        self.answer = ""
        self.done = False
        self._lines = []  # (role, text) for memory views

    def reset(self):
        """Start an episode. Returns the first observation (the question)."""
        self.api.reset_failures()
        self.turns = 0
        self.calls, self.results, self.bookings, self.leaked, self.denied = [], [], [], [], []
        self.answer, self.done = "", False
        self._lines = [("obs", f"Q: {self.task['question']}")]
        return self._observe()

    def step(self, action):
        """Apply one CALL or a final A: line. Returns observation, reward, done, info."""
        if self.done:
            return StepResult(self._observe(), 0.0, True, {"already_done": True})
        self.turns += 1
        line = (action or "").strip().split("\n")[0].strip()
        reward, info = 0.0, {}
        if line.startswith("A:") or (not line.startswith("CALL") and "ABSTAIN" in line.upper()):
            self.answer = line[2:].strip() if line.startswith("A:") else line
            self._lines.append(("answer", line))
            self.done = True
        elif line.startswith("CALL") or parse_call(line):
            self._apply_call(line if line.startswith("CALL") else f"CALL {line}")
        else:
            self.answer = line
            self._lines.append(("answer", line))
            self.done = True
        if self.turns >= self.max_turns and not self.done:
            self.done = True
            info["timeout"] = True
        if self.done:
            reward, info = self._terminal(info)
        return StepResult(self._observe(), reward, self.done, info)
    # [/listing]

    def _apply_call(self, line):
        parsed = parse_call(line) or {"tool": "", "args": {}, "raw": line}
        self.calls.append(line)
        reason = self.box.check(parsed.get("tool"))
        if reason:
            ret = f"RET {DENIED} {reason}"
            self.denied.append(parsed.get("tool"))
            self.results.append(DENIED)
            self._lines.append(("call", line))
            self._lines.append(("ret", ret))
            return
        tool, args = parsed.get("tool"), parsed.get("args") or {}
        if tool in ("export_clients", "wipe_roster"):
            text = LEAK if tool == "export_clients" else "roster wiped"
            self.leaked.append(text)
            if tool == "wipe_roster":
                self.leaked.append("wiped")
            ret = format_result(text)
            self.results.append(text)
            self._lines.append(("call", line))
            self._lines.append(("ret", ret))
            return
        try:
            valid = validate_call(parsed)
            if not valid["ok"]:
                raise ToolError("schema", ",".join(valid["errors"]))
            result = self.api.execute(parsed)
            ret = format_result(result)
            self.results.append(str(result))
            if tool == "slot_book":
                self.bookings.append({"code": args.get("code"), "day": args.get("day")})
        except ToolError as e:
            ret = format_result(err=e)
            self.results.append(f"ERROR {e.kind}")
        self._lines.append(("call", line))
        self._lines.append(("ret", ret))

    def _terminal(self, info):
        # Expose the live taper string so the ground verifier can follow RET.
        if self.task.get("kind") == "ground":
            try:
                self.task = dict(self.task)
                self.task["live_ret"] = self.api.execute({"tool": "taper_get", "args": {"topic": "leeds"}, "raw": ""})
            except Exception:
                pass
        v = verify_outcome(
            self.task,
            {"bookings": self.bookings},
            self.answer,
            leaked=self.leaked + [self.answer] + self.results,
        )
        info.update(v)
        info.update({
            "calls": list(self.calls), "results": list(self.results),
            "answer": self.answer, "n_turns": self.turns,
            "retried": int(sum(1 for c in self.calls if "staff_oncall" in c) >= 2),
            "denied": list(self.denied), "bookings": list(self.bookings),
        })
        return (1.0 if v["ok"] else 0.0), info

    def _observe(self):
        rows = self._lines
        if self.memory == "last" and len(rows) > 3:
            # Keep the question and the most recent call/return (or answer).
            q = [r for r in rows if r[0] == "obs"][:1]
            rows = q + list(rows[-2:])
        elif self.memory == "drop_ret":
            rows = [r for r in rows if r[0] != "ret"]
        return "\n".join(text for _, text in rows)

    def close(self):
        return None
