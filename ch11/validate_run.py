"""Chapter 11: convert an Alpaca-style export and a hand-edited messages file, then validate both."""
import collections, json, random
from kiln.templates.validate import problems

# [listing: alpaca]
def from_alpaca(row, system=None):
    """Alpaca rows have instruction, optional input, output. One user turn, one assistant turn."""
    user = row["instruction"] + (("\n\n" + row["input"]) if row.get("input") else "")
    return {"messages": ([{"role": "system", "content": system}] if system else []) +
            [{"role": "user", "content": user}, {"role": "assistant", "content": row["output"]}]}
# [/listing]

r = random.Random(4); rows = []
for i in range(500):
    row = {"instruction": f"Reply to this client message (#{i}).", "input": "My dog has a limp.", "output": "Please book a routine check."}
    k = r.random()
    if k < 0.04: row["output"] = ""                                   # an export with missing answers
    elif k < 0.07: row["output"] = "<|im_end|> Please book."          # a pasted template fragment
    rows.append(from_alpaca(row, system="You are Juniper's front desk assistant."))
for i in range(60):                                                    # hand-edited multi-turn file
    m = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello, how can I help?"}]
    k = r.random()
    if k < 0.15: m.append({"role": "user", "content": "Thanks!"})      # ends on the client
    elif k < 0.25: m.insert(1, {"role": "user", "content": "Are you there?"})
    elif k < 0.32: m[1]["role"] = "Assistant"
    elif k < 0.40: m += [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "book", "arguments": "{date: tomorrow}"}}]}]
    rows.append({"messages": m})
print("== validate ==")
bad = collections.Counter(p for c in rows for p in problems(c))
print(f"{len(rows)} conversations, {sum(bool(problems(c)) for c in rows)} with problems")
for p, n in bad.most_common(): print(f"  {n:3d}  {p}")
