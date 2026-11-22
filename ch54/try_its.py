"""Three scripted variations: a wrong-domain imatrix, packing the head, and a template-less file."""
import copy, json
import torch
from kiln.quant.kquant import apply_model as apply_kquant
from kiln.artefact import gguf_lite
import common as C


def main():
    def run(log):
        model, tok = C.load_merged_scribe()
        calib, test = C.calib_and_eval_rows()
        batches = C.conversation_ids(tok, test)
        calib_ids = C.conversation_ids(tok, calib)
        text = C.probe_text(tok)
        ref = model(**tok(text, return_tensors="pt", add_special_tokens=False)).logits.float()
        imat = C.collect_imatrix(model, calib_ids, skip=C.SKIP_HEAD)

        # 1. Wrong-domain imatrix: random unit-variance inputs, not Scribe conversations.
        wrong = {}
        with torch.no_grad():
            for name, mod in C.iter_linears(model, skip=C.SKIP_HEAD):
                # One shot of N(0,1) through the layer's in_features, squared mean.
                x = torch.randn(64, 32, mod.in_features)
                wrong[name] = x.reshape(-1, mod.in_features).pow(2).mean(0)
        def pack_and_grade(m, imat_use, skip, tag):
            n, packed, rmse, _ = apply_kquant(m, kind="q4_k", imatrix=imat_use, skip=skip)
            rest = C.stored_rest_bytes(m, skip, packed)
            ppl, _ = C.perplexity(m, batches)
            gap = C.logit_gap(m, ref, tok, text)
            grades, _ = C.evaluate_scribe(m, tok, test, log)
            params = sum(p.numel() for p in model.parameters())
            log(f"== try {tag} ==")
            log(f"packed {packed}  total {rest}  bpw {8*rest/params:.3f}  weight_rmse {rmse:.6f}  "
                f"ppl {ppl:.4f}  logit_max {gap[0]:.4f}")
            log("scribe {tag}  format {format}  all {all}  stopped {stopped}".format(tag=tag, **grades))
            return {"packed": packed, "total_stored": rest, "bpw": 8 * rest / params,
                    "weight_rmse": rmse, "ppl": ppl, "logit_max": gap[0],
                    "format": grades["format"], "all": grades["all"], "stopped": grades["stopped"]}

        m1 = copy.deepcopy(model)
        row_ok = pack_and_grade(m1, imat, C.SKIP_HEAD, "q4k_ima_scribe")
        C.drop(m1)
        m2 = copy.deepcopy(model)
        row_wrong = pack_and_grade(m2, wrong, C.SKIP_HEAD, "q4k_ima_random")
        C.drop(m2)

        # 2. Pack the head as well as the body.
        m3 = copy.deepcopy(model)
        row_head = pack_and_grade(m3, imat, (), "q4k_ima_with_head")
        C.drop(m3)

        # 3. A container written without the chat template. The file is smaller by
        # the template text; the verifier refuses it. Grades are unchanged only
        # because this script still holds the tokenizer in memory.
        m4 = copy.deepcopy(model)
        apply_kquant(m4, kind="q4_k", imatrix=imat, skip=C.SKIP_HEAD)
        C.GGUF_DIR.mkdir(parents=True, exist_ok=True)
        meta_ok = {"general.name": "scribe", "tokenizer.chat_template":
                   (C.ART / "chat_template.jinja").read_text()}
        meta_bad = {"general.name": "scribe"}
        tens = {n: (p.detach().cpu(), "q4_k") for n, p in m4.named_parameters()}
        nb_ok = gguf_lite.write(C.GGUF_DIR / "scribe-with-template.kggf", tens, meta_ok)
        nb_bad = gguf_lite.write(C.GGUF_DIR / "scribe-no-template.kggf", tens, meta_bad)
        _, meta_r, _ = gguf_lite.read(C.GGUF_DIR / "scribe-no-template.kggf")
        refused = not bool(meta_r.get("tokenizer.chat_template"))
        log("== try no-template ==")
        log(f"file_with {nb_ok}  file_without {nb_bad}  refused {int(refused)}")
        C.drop(m4)
        C.drop(model)
        return {
            "q4k_ima_scribe": row_ok,
            "q4k_ima_random": row_wrong,
            "q4k_ima_with_head": row_head,
            "no_template": {"file_with": nb_ok, "file_without": nb_bad, "refused": refused},
        }

    C.cached("try_its", run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
