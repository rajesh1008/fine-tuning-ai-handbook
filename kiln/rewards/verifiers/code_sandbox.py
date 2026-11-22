"""A deliberately tiny Python sandbox for short, import-free snippets.

The sandbox is a checker, not a general interpreter. User code is compiled,
run with a restricted builtin set, and killed on a wall-clock timeout. It is
the tool this chapter uses to score a unit test, not a way to run untrusted
workloads at full language fidelity.
"""
import signal


SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "len": len,
    "list": list, "max": max, "min": min, "print": print, "range": range,
    "round": round, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
}


class SandboxError(Exception):
    pass


def _looks_unsafe(src):
    low = src.lower()
    banned = ("import ", "import\t", "__", "open(", "eval(", "exec(",
              "compile(", "getattr", "setattr", "globals", "locals",
              "breakpoint", "os.", "sys.", "subprocess", "pathlib")
    return any(b in low or b in src for b in banned)


class _Timeout:
    def __init__(self, seconds):
        self.seconds = seconds

    def __enter__(self):
        def handler(signum, frame):
            raise SandboxError("timeout")
        self._prev = signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, self.seconds)
        return self

    def __exit__(self, *exc):
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, self._prev)
        return False


def _run_tests(src, tests, env):
    exec(compile(src, "<sandbox>", "exec"), env, env)
    passed = 0
    for stmt in tests:
        exec(compile(stmt, "<test>", "exec"), env, env)
        passed += 1
    return passed


# [listing: code-sandbox]
def verify_code(src, tests, timeout=0.5):
    """Run `tests` against `src` in a restricted interpreter. Reward 1 if every test passes."""
    info = {"ok": False, "n_tests": len(tests), "passed": 0, "error": None}
    if _looks_unsafe(src):
        info["error"] = "unsafe"
        return 0.0, info
    env = {"__builtins__": SAFE_BUILTINS}
    try:
        with _Timeout(timeout):
            info["passed"] = _run_tests(src, tests, env)
        info["ok"] = True
        return 1.0, info
    except Exception as e:
        info["error"] = type(e).__name__
        return 0.0, info
# [/listing]
