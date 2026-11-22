"""55.2 and 55.5: width, depth and head pruning, then a short distillation recovery."""
import time
import torch
import torch.nn.functional as F
import common as C
from kiln import scribe
from kiln.train.sft import tokenise
from kiln.prune.structured import (
    prune_mlp_width_frac, drop_layers, prune_attention_heads, layer_weight_energy,
)
from kiln.prune.methods import flops_mlp, flops_attn


def recover_distill(student, teacher, tok, train_rows, steps=20, lr=5e-5,
                    masked=True, log=print, bs=4, n_data=128):
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student.train()
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=lr)
    recs = [tokenise(tok, scribe.messages(e, True)) for e in train_rows[:n_data]]
    t0 = time.time()
    last = None
    i = 0
    for step in range(1, steps + 1):
        opt.zero_grad()
        acc = 0.0
        seen = 0
        for _ in range(bs):
            rec = recs[i % len(recs)]
            i += 1
            ids = torch.tensor([rec["input_ids"]], dtype=torch.long)
            mask = torch.tensor(rec["completion_mask"], dtype=torch.long)
            if not masked:
                mask = torch.ones_like(mask)
            with torch.no_grad():
                tlog = teacher(ids).logits
            slog = student(ids).logits
            m = mask[1:].bool()
            if int(m.sum()) == 0:
                continue
            s = slog[0, :-1][m]
            t = tlog[0, :-1][m]
            loss = F.kl_div(torch.log_softmax(s, dim=-1), torch.softmax(t, dim=-1),
                            reduction="batchmean")
            (loss / bs).backward()
            acc += float(loss)
            seen += 1
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        last = acc / max(seen, 1)
        if step in (1, steps) or step % 5 == 0:
            log(f"recover step {step:3d}  kl {last:.4f}  ({time.time() - t0:.0f}s)")
    student.eval()
    return last


def rank_layers(model):
    scores = [layer_weight_energy(layer) for layer in model.gpt_neox.layers]
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    return scores, order


def main():
    calib_rows, eval_rows = C.calib_and_eval_rows()
    train_rows, _ = C.calib_and_eval_rows()  # 32 is short; use full train split below
    from kiln import scribe as S
    train_all = S.splits()[0]

    def prep():
        model, tok = C.load_merged_scribe()
        ppl_batches = C.conversation_ids(tok, eval_rows)
        probe = C.probe_text(tok)
        ids = tok(probe, return_tensors="pt", add_special_tokens=False)
        ref_logits = model(**ids).logits.float().contiguous()
        acts = C.collect_act_l2(model, C.conversation_ids(tok, calib_rows))
        scores, order = rank_layers(model)
        return model, tok, ppl_batches, probe, ref_logits, acts, scores, order

    model, tok, ppl_batches, probe, ref_logits, acts, scores, order = prep()

    def rank_log(log):
        log("== layer-energy ==")
        log("energies " + " ".join(f"{i}:{s:.1f}" for i, s in enumerate(scores)))
        log(f"drop_order {order}")
        return {"energies": scores, "order": order}
    C.cached("layer-energy", rank_log)

    def run_variant(key, label, apply_fn, recover=False, masked=True):
        def fn(log, recover=recover, masked=masked):
            log(f"== {key} ==")
            m, tok2 = C.load_merged_scribe()
            apply_fn(m)
            row = C.grade_pack(m, tok2, eval_rows, ppl_batches, log, label,
                               ref_logits=ref_logits, probe=probe)
            row["params"] = C.param_count(m)
            # theoretical MLP FLOPs after width shrink, if any
            inter = m.gpt_neox.layers[0].mlp.dense_h_to_4h.out_features if hasattr(m.gpt_neox.layers[0], "mlp") else 0
            n_alive = sum(1 for layer in m.gpt_neox.layers if hasattr(layer, "mlp"))
            row["mlp_intermediate"] = int(inter) if hasattr(m.gpt_neox.layers[0], "mlp") else None
            row["alive_layers"] = int(n_alive)
            row["flops_mlp"] = n_alive * 2 * C.HIDDEN * (inter or C.INTERMEDIATE)
            t = C.forward_seconds(m, tok2)
            log(f"forward_s {t:.4f}  alive_layers {n_alive}  mlp_intermediate {inter if hasattr(m.gpt_neox.layers[0], 'mlp') else 'skip'}")
            row["forward_s"] = float(t)
            if recover:
                teacher, _ = C.load_merged_scribe()
                last = recover_distill(m, teacher, tok2, train_all, steps=20, lr=5e-5,
                                       masked=masked, log=log, bs=4, n_data=128)
                row["recover_kl"] = float(last)
                row["recover_masked"] = bool(masked)
                row2 = C.grade_pack(m, tok2, eval_rows, ppl_batches, log, label + "-recovered",
                                    ref_logits=ref_logits, probe=probe)
                row2["recover_kl"] = float(last)
                row2["recover_masked"] = bool(masked)
                row2["params"] = C.param_count(m)
                C.drop(teacher)
                C.drop(m)
                return {"before": row, "after": row2}
            C.drop(m)
            return row
        return C.cached(key, fn)

    run_variant("struct-mlp-0.75", "mlp-width-25",
                lambda m: prune_mlp_width_frac(m, 0.75, acts=acts))
    run_variant("struct-mlp-0.50", "mlp-width-50",
                lambda m: prune_mlp_width_frac(m, 0.50, acts=acts))
    # drop the lowest-energy layer, and as a contrast the first layer
    run_variant("struct-depth-lowest", "depth-drop-lowest",
                lambda m: drop_layers(m, [order[0]]))
    run_variant("struct-depth-first", "depth-drop-first",
                lambda m: drop_layers(m, [0]))
    run_variant("struct-depth-two", "depth-drop-two-lowest",
                lambda m: drop_layers(m, order[:2]))
    run_variant("struct-heads-1", "heads-drop-1",
                lambda m: [prune_attention_heads(layer, [3]) for layer in m.gpt_neox.layers])

    run_variant("struct-mlp-0.50-recover", "mlp-width-50",
                lambda m: prune_mlp_width_frac(m, 0.50, acts=acts), recover=True, masked=True)
    run_variant("struct-depth-lowest-recover", "depth-drop-lowest",
                lambda m: drop_layers(m, [order[0]]), recover=True, masked=True)

    C.drop(model)


if __name__ == "__main__":
    main()
