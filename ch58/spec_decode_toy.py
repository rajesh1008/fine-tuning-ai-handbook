"""The greedy accept/reject rule used by the Chapter 58 teaching server."""


# [listing: spec-accept]
def accept_draft(draft_ids, target_preds):
    """Greedy accept. target_preds[i] is the target argmax after tokens[i].

    tokens is [last_confirmed] + draft_ids, so target_preds[0] should match
    draft_ids[0] if the first drafted token is right. A full accept returns
    a bonus token at target_preds[len(draft_ids)].
    """
    accepted = []
    for i, d in enumerate(draft_ids):
        if d != target_preds[i]:
            return accepted, target_preds[i]
        accepted.append(d)
    return accepted, target_preds[len(draft_ids)]
# [/listing]


if __name__ == "__main__":
    from ch58.common import cached
    def run(log):
        # three hand checks of the rule, not model timings
        cases = [
            ([10, 11, 12], [10, 11, 12, 99], [10, 11, 12], 99),
            ([10, 11, 12], [10, 77, 12, 99], [10], 77),
            ([10, 11], [20, 11, 99], [], 20),
        ]
        ok = True
        for d, p, exp_acc, exp_b in cases:
            acc, b = accept_draft(d, p)
            log(f"draft {d} preds {p} -> acc {acc} bonus {b}")
            if acc != exp_acc or b != exp_b:
                ok = False
        log(f"rule_ok {ok}")
        return {"rule_ok": ok}
    cached("spec-rule", run)
