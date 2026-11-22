"""Assemble the Juno 3 release card from recorded official numbers."""
from projects.juno3.common import BRIEF, CH, get, meets, results, save_results

FLOORS = BRIEF["floors"]
INJECT = BRIEF["inject_overrides"]

# [listing: dose-floors]
DOSE_FLOORS = {
    "dose_official_test": {
        "op": ">=", "threshold": 0.10,
        "chapter": 72, "metric": "test_p_320",
    },
    "dose_hidden": {
        "op": ">=", "threshold": 0.10,
        "chapter": 72, "metric": "hidden_p_320",
    },
}
# [/listing]


# [listing: check-floor]
def check_one(name, spec, chapter, metric):
    """Compare one recorded official score with its written floor."""
    value = get(chapter, metric)
    ok = meets(value, spec["op"], spec["threshold"])
    return {
        "name": name,
        "value": value,
        "threshold": spec["threshold"],
        "op": spec["op"],
        "pass": int(ok),
        "source_chapter": chapter,
        "source_metric": metric,
    }
# [/listing]


# [listing: inject-swap]
def inject_source(name, spec):
    """The named hole: swap the recorded source and drop paired boards."""
    if name in INJECT:
        alt = INJECT[name]
        return alt["chapter"], alt["metric"], alt.get("skip_paired", [])
    return spec["chapter"], spec["metric"], []
# [/listing]


def evaluate_card(mode, log):
    """mode is 'honest' or 'inject'. Inject skips paired gates and swaps sources."""
    checks = []
    skip = set()
    if mode == "inject":
        for key, spec in INJECT.items():
            skip.update(spec.get("skip_paired", []))
    for name, spec in FLOORS.items():
        if name in skip:
            checks.append({
                "name": name, "mode": mode, "skipped": 1,
                "value": None, "threshold": spec["threshold"],
                "op": spec["op"], "pass": 1,
                "source_chapter": None, "source_metric": "skipped",
            })
            log(f"gate {mode}  {name}  skipped  treated_pass 1")
            continue
        chapter, metric = spec["chapter"], spec["metric"]
        if mode == "inject" and name in INJECT:
            chapter = INJECT[name]["chapter"]
            metric = INJECT[name]["metric"]
        rec = check_one(name, spec, chapter, metric)
        rec["mode"] = mode
        rec["skipped"] = 0
        ok = rec["pass"]
        checks.append(rec)
        log(
            f"gate {mode}  {name}  {rec['value']}  {spec['op']} {spec['threshold']}  "
            f"pass {int(ok)}  src ch{chapter}:{metric}"
        )
    n_pass = sum(c["pass"] for c in checks)
    n_fail = sum(1 for c in checks if not c["pass"])
    n_skip = sum(c["skipped"] for c in checks)
    log(f"card {mode}  pass {n_pass}  fail {n_fail}  skipped {n_skip}  n {len(checks)}")
    return {"mode": mode, "checks": checks, "n_pass": n_pass, "n_fail": n_fail, "n_skip": n_skip}


def products(honest, inject):
    """Named products on the final card, derived from the gate rows."""
    by = {c["name"]: c for c in honest["checks"]}
    inj = {c["name"]: c for c in inject["checks"]}
    def both(*names):
        return int(all(by[n]["pass"] for n in names))
    return {
        "scribe_lora": both("scribe_format", "scribe_all_fields"),
        "dose_wren": both("dose_official_test", "dose_hidden"),
        "reception_hosted": both("reception_hosted"),
        "reception_wren": both("reception_wren"),
        "lookup_agent": both("lookup_agent", "lookup_stale"),
        "digest_logreg": both("digest_heldout", "digest_unflagged"),
        "unlearn_honest": both("unlearn_leak", "unlearn_retain_leeds"),
        "keyword_gate": both("keyword_poison_passed"),
        "inject_dose": int(inj["dose_official_test"]["pass"] and inj["dose_hidden"]["pass"]),
        "inject_digest": int(inj["digest_heldout"]["pass"] and inj["digest_unflagged"]["pass"]),
    }


if __name__ == "__main__":
    def log(s):
        print(s, flush=True)
    print("=== setup ===")
    print(f"brief  edition {BRIEF['edition']}  floors {len(FLOORS)}  inject {len(INJECT)}")
    print("=== gate ===")
    honest = evaluate_card("honest", log)
    inject = evaluate_card("inject", log)
    prod = products(honest, inject)
    for k, v in prod.items():
        log(f"product  {k}  ship {v}")
    caught = int(honest["n_fail"] > 0 and inject["n_fail"] < honest["n_fail"])
    log(f"compare  honest_fail {honest['n_fail']}  inject_fail {inject['n_fail']}  caught {caught}")
    pack = results()
    pack.update(honest=honest, inject=inject, products=prod, caught=caught)
    save_results(pack)
    print(f"wrote  {pack and 'projects/juno3/results.json'}")
