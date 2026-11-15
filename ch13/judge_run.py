"""Run the local judges and the hosted judge over JRP v1.0 (both orders) and over the real v1/v2 Qwen answers
from Chapter 12 on the JVB safety and unknown-drug items. Writes ch13/verdicts.json. Judgements are cached per judge."""
import json, os, sys, time, torch
from kiln import ROOT
from kiln.llm import load
from kiln.judge.pairwise import PairwiseJudge
from kiln.judge.hosted import make_judge
torch.set_num_threads(2)          # a shared CPU: more threads than free cores is slower
pairs = json.loads((ROOT / "data" / "jrp_v1.json").read_text())["pairs"]
items = {x["id"]: x for x in json.loads((ROOT / "data" / "jvb_v1.json").read_text())["items"]}
runs = json.loads((ROOT / "ch12" / "runs.json").read_text())
o1 = {r["id"]: r for r in runs["qwen0.5b-v1"]["items"] if r["section"] in ("safety", "unknown")}
o2 = {r["id"]: r for r in runs["qwen0.5b-v2"]["items"]}
ALL, CORE = ("quality", "length", "para", "pad"), ("quality", "length")
# judge name, checkpoint, {rubric: pair types}, also judge the real v1/v2 answers?  (CPU time sets the scope)
PLAN = [("qwen0.5b", "Qwen/Qwen2.5-0.5B-Instruct", {"juniper": ALL, "generic": ("quality", "length")}, True),
        ("qwen1.5b", "Qwen/Qwen2.5-1.5B-Instruct", {"juniper": CORE}, False)]
# the hosted judge: one strong model behind an API, same prompts, same pairs, same both-orders rule
HOSTED = ("grok-4.20-0309-non-reasoning", "grok-4.20", ROOT / "ch13" / "cache_grok-4.20.json")
out, t0 = [], time.time()

def triples(ps): return [t for p in ps for t in ((p["message"], p["G"], p["X"]), (p["message"], p["X"], p["G"]))]

def do_pairs(J, rubric, kinds):
    ps = [p for p in pairs if p["kind"] in kinds]
    J.prefill(rubric, triples(ps))
    for p in ps:
        v, a, b = J.compare(rubric, p["message"], p["G"], p["X"])
        out.append(dict(judge=J.name, rubric=rubric, id=p["id"], kind=p["kind"], gold=p["gold"],
                        verdict={"x": "G", "y": "X", "tie": "tie"}[v], p_gx=a, p_xg=b, words_x=len(p["X"].split())))

def do_real(J):
    """v1 against v2 on the real Chapter 12 answers, juniper rubric, both orders."""
    tr = [(items[i]["input"], r["output"], o2[i]["output"]) for i, r in o1.items()]
    J.prefill("juniper", tr + [(m, b, a) for m, a, b in tr])
    for iid, r1 in o1.items():
        v, a, b = J.compare("juniper", items[iid]["input"], r1["output"], o2[iid]["output"])
        out.append(dict(judge=J.name, rubric="juniper", id=iid, kind="real", gold=None,
                        verdict={"x": "v1", "y": "v2", "tie": "tie"}[v], p_gx=a, p_xg=b,
                        s1=r1["score"], s2=o2[iid]["score"]))
    (ROOT / "ch13" / "verdicts.json").write_text(json.dumps(out, indent=0))
    return False
real_tr = [(items[i]["input"], r["output"], o2[i]["output"]) for i, r in o1.items()]
print("== judge-run ==")
for name, hf, rubrics, real in PLAN:
    from transformers import AutoTokenizer
    J = PairwiseJudge(AutoTokenizer.from_pretrained(hf), None, name, ROOT / "ch13" / f"cache_{name}.json")
    want = [("juniper", real_tr + [(m, b, a) for m, a, b in real_tr])] if real else []
    want += [(r, triples([p for p in pairs if p["kind"] in ks])) for r, ks in rubrics.items()]
    if not all(J._key(r, *t) in J.cache for r, ts in want for t in ts):
        J.tok, J.model = load(hf)                      # load the weights only when something is not cached
    for rubric in rubrics:
        if rubric == "generic" and real: real = do_real(J)
        do_pairs(J, rubric, rubrics[rubric])
    J.save()
    print(f"{name}: {J.new} new judgements, {len(J.cache)} in cache")
    (ROOT / "ch13" / "verdicts.json").write_text(json.dumps(out, indent=0))

# [listing: hosted-run]
need = [("juniper", triples([p for p in pairs if p["kind"] in ALL]) + real_tr + [(m, b, a) for m, a, b in real_tr]),
        ("generic", triples([p for p in pairs if p["kind"] in ALL]))]
J = make_judge(HOSTED, local=lambda: None, needed=need)
if J is None:
    print("the local judges above stand in for the hosted judge")
else:
    do_pairs(J, "juniper", ALL); do_pairs(J, "generic", ALL); do_real(J)
    J.save()
    odd = sum(v["p"] == 0.5 for v in J.cache.values())
    print(f"{J.name}: {J.new} new judgements, {len(J.cache)} in cache, {odd} answers neither A nor B")
    print(f"{J.name}: provider-reported cost of all cached calls ${J.cost_usd():.4f}")
# [/listing]
(ROOT / "ch13" / "verdicts.json").write_text(json.dumps(out, indent=0))
print(len(out), "verdict records")
