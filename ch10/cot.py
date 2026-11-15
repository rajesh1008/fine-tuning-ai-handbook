"""Chapter 10: dosing reasoning traces from the teacher, verified against the formulary; tool-call traces."""
import collections, json
from kiln.synth.teacher import Teacher
from kiln.synth.cot_gen import dose_items, cot_prompt, verify, tool_call_valid
from kiln.scoreboard import Scoreboard
T = Teacher(); items = dose_items(60, seed=3)
# [listing: cot-run]
print("== cot ==")
for formulary in (True, False):
    outs = T.batch([cot_prompt(it, formulary) for it in items], max_tokens=600)
    res = [verify(it, o["text"]) for it, o in zip(items, outs)]
    why = collections.Counter(w for ok, w in res if not ok)
    print(f"formulary in prompt={formulary!s:5s}  accepted {sum(ok for ok, _ in res)}/60  rejected {dict(why)}")
    Scoreboard().record(10, "cot_verified_rate_with_formulary" if formulary else "cot_verified_rate_without",
                        round(sum(ok for ok, _ in res) / 60, 3), "fraction", "teacher dosing traces passing the formulary check")
# [/listing]
print("== cot-example ==")
it = next(i for i in items if i["answer"] is None); o = T.complete(cot_prompt(it, False), max_tokens=600)["text"]
print(it["q"]); print(o.strip()[-260:])
# [listing: tool-run]
TOOL = ('You can call one tool: formulary_lookup(drug: string, species: "dog"|"cat"|"rabbit", weight_kg: number). '
        'Reply with only a JSON object {"name": "formulary_lookup", "arguments": {...}} for this request:\n')
reqs = [f"Owner says: my {it['species']} weighs {it['kg']} kilos, the vet mentioned {it['drug']}, how much is that?" for it in items[:30]]
outs = T.batch([TOOL + q for q in reqs], max_tokens=150)
res = [tool_call_valid(o["text"]) for o in outs]
print("== tools ==")
print(f"schema-valid {sum(ok for ok, _ in res)}/30  failures {dict(collections.Counter(w for ok, w in res if not ok))}")
print("example:", outs[0]["text"].strip()[:160].replace("\n", " "))
# [/listing]
