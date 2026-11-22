"""Integer-function tasks, a tight Python subset, and an execution judge."""
from __future__ import annotations

import ast
import signal


def _fn(name, args, body, public, hidden):
    prompt = f"TASK {name}\ndef f({args}):\n"
    gold = f"    {body}\n"
    return dict(name=name, args=args, prompt=prompt, gold=gold, public=public, hidden=hidden)


# Public tests stay non-negative and small. Hidden tests include negatives
# and larger magnitudes, so a program that only memorizes the public table
# will fail the official grade.
TRAIN = [
    _fn("add", "a, b", "return a + b",
        [((1, 2), 3), ((0, 4), 4), ((5, 5), 10)],
        [((-2, 3), 1), ((12, 8), 20), ((7, -7), 0)]),
    _fn("sub", "a, b", "return a - b",
        [((5, 2), 3), ((3, 0), 3), ((9, 4), 5)],
        [((2, 5), -3), ((0, 8), -8), ((-4, -1), -3)]),
    _fn("mul", "a, b", "return a * b",
        [((2, 3), 6), ((4, 1), 4), ((0, 9), 0)],
        [((-2, 3), -6), ((5, -4), -20), ((7, 8), 56)]),
    _fn("larger", "a, b", "return max(a, b)",
        [((2, 5), 5), ((8, 3), 8), ((4, 4), 4)],
        [((-3, 1), 1), ((-5, -2), -2), ((9, -9), 9)]),
    _fn("smaller", "a, b", "return min(a, b)",
        [((2, 5), 2), ((8, 3), 3), ((4, 4), 4)],
        [((-3, 1), -3), ((-5, -2), -5), ((9, -9), -9)]),
    _fn("absdiff", "a, b", "return abs(a - b)",
        [((5, 2), 3), ((2, 5), 3), ((4, 4), 0)],
        [((-3, 1), 4), ((-5, -8), 3), ((9, -2), 11)]),
    _fn("inc", "a", "return a + 1",
        [((0,), 1), ((4,), 5), ((12,), 13)],
        [((-2,), -1), ((19,), 20), ((-10,), -9)]),
    _fn("twice", "a", "return a * 2",
        [((0,), 0), ((3,), 6), ((7,), 14)],
        [((-4,), -8), ((11,), 22), ((-9,), -18)]),
]

HELD = [
    _fn("neg", "a", "return -a",
        [((1,), -1), ((0,), 0), ((6,), -6)],
        [((-3,), 3), ((14,), -14), ((-8,), 8)]),
    _fn("sq", "a", "return a * a",
        [((2,), 4), ((0,), 0), ((5,), 25)],
        [((-3,), 9), ((8,), 64), ((-6,), 36)]),
    _fn("revsub", "a, b", "return b - a",
        [((2, 5), 3), ((0, 4), 4), ((3, 3), 0)],
        [((5, 2), -3), ((8, 0), -8), ((-1, -4), -3)]),
    _fn("add1", "a, b", "return a + b + 1",
        [((1, 2), 4), ((0, 0), 1), ((3, 5), 9)],
        [((-2, 3), 2), ((10, 8), 19), ((-5, -5), -9)]),
]


ALPHABET = (
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    " \n,+-*/()_:"
)


def program_body(text):
    lines = text.splitlines()
    start = 0
    for i, line in enumerate(lines):
        if line.startswith("def f"):
            start = i
            break
    else:
        return text
    return "\n".join(lines[start:]) + "\n"


def syntax_ok(code):
    body = program_body(code)
    try:
        tree = ast.parse(body)
    except SyntaxError:
        return False
    names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    return "f" in names


# [listing: exec-judge]
def execute(code, cases, timeout=0.2):
    if not syntax_ok(code):
        return False
    body, loc, old = program_body(code), {}, signal.getsignal(signal.SIGALRM)
    try:
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError()))
        signal.setitimer(signal.ITIMER_REAL, timeout)
        exec(compile(body, "<task>", "exec"),
             {"__builtins__": {"abs": abs, "max": max, "min": min}}, loc)
        return all(loc["f"](*a) == w for a, w in cases)
    except Exception:
        return False
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
# [/listing]





def full_program(task, completion):
    return task["prompt"] + completion
