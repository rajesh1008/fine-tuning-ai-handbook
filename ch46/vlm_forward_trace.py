"""Token budgets and a single forward-pass trace of the teaching two-tower VLM."""
from __future__ import annotations

import torch

from common import PROMPT, SEED, cached, caption
from images import all_cells, batch, our_tokens, qwen_tokens, tensor
from train_eval import make_model
from kiln.wren import encode
from vlm import VisionConfig, VisionEncoder


def main():
    def _params(log):
        model = make_model()
        parts = model.n_params_parts()
        vc, lc = model.vision_c, model.lang_c
        log(f"params encoder {parts['encoder']}  projector {parts['projector']}  "
            f"lm {parts['lm']}  total {parts['total']}")
        log(f"vision size {vc.size}  patch {vc.patch}  d {vc.d}  layers {vc.n_layer}  "
            f"tokens {model.encoder.n_tokens()}")
        log(f"lm d {lc.d}  layers {lc.n_layer}  heads {lc.n_head}  kv {lc.n_kv_head}  "
            f"ctx {lc.ctx}  vocab {lc.vocab}")
        return parts

    parts = cached("params", _params)

    def _tokens(log):
        sizes = (32, 64, 128, 256)
        patch = 8
        rows = []
        enc = VisionEncoder(VisionConfig(size=64, patch=patch, d=64, n_layer=2, n_head=4))
        rec = all_cells()[0]
        for s in sizes:
            n = our_tokens(s, patch)
            # Measure the encoder at this resolution (position embeddings interpolate).
            x = tensor(rec, s).unsqueeze(0)
            with torch.no_grad():
                y = enc(x)
            rows.append({"size": s, "patch": patch, "tokens": n, "measured": int(y.shape[1])})
            log(f"our size {s}  patch {patch}  tokens {n}  measured {int(y.shape[1])}")
        # Qwen2.5-VL formula, calculation only: no Qwen weights are loaded.
        qwen_sizes = ((224, 224), (336, 336), (448, 448), (672, 672), (1920, 1080))
        qrows = []
        for h, w in qwen_sizes:
            v, hh, ww = qwen_tokens(h, w)
            qrows.append({"h": h, "w": w, "tokens": v, "resized_h": hh, "resized_w": ww})
            log(f"qwen {h}x{w}  resized {hh}x{ww}  tokens {v}  (formula, not a model run)")
        return {"ours": rows, "qwen": qrows}

    toks = cached("token-budget", _tokens)

    def _trace(log):
        model = make_model()
        rec = all_cells()[0]
        imgs = tensor(rec, 64).unsqueeze(0)
        idx = torch.tensor([encode(PROMPT + rec["caption"])], dtype=torch.long)
        with torch.no_grad():
            vis = model.encode_image(imgs)
            loss, logits, nv = model(imgs, idx, targets=idx, prompt_len=len(encode(PROMPT)))
        log(f"trace id {rec['id']}  caption {rec['caption']!r}  prompt_bytes {len(encode(PROMPT))}  "
            f"text_bytes {idx.shape[1]}  vis_tokens {nv}  vis_shape {list(vis.shape)}  "
            f"logits {list(logits.shape)}  fresh_loss {float(loss):.4f}")
        log(f"prefix is visual: first {nv} positions are projected image tokens, "
            f"then {idx.shape[1]} byte tokens of the prompt plus the caption")
        return {
            "id": rec["id"], "caption": rec["caption"], "prompt_bytes": len(encode(PROMPT)),
            "text_bytes": int(idx.shape[1]), "vis_tokens": int(nv),
            "vis_shape": list(vis.shape), "logits_shape": list(logits.shape),
            "fresh_loss": round(float(loss), 4),
        }

    cached("forward-trace", _trace)
    print("done vlm_forward_trace")


if __name__ == "__main__":
    main()
