"""Three try-its: freeze the encoder, recount tokens at patch 8, and drop the projector."""
from __future__ import annotations
from pathlib import Path

import time

import torch

from common import PROMPT, SEED, cached, caption
from images import all_cells, make_split, our_tokens, tensor
from train_eval import blank_images, grade, load_model, make_model, train_one
from vlm import TwoTower, VisionConfig
from kiln.wren import WrenConfig, encode
from common import results


def main():
    train_recs, test_recs = make_split(384, 64, seed=SEED)

    def _freeze(log):
        # Fine-tune only the projector and the language model; the ViT stays random.
        model = make_model()
        for p in model.encoder.parameters():
            p.requires_grad = False
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=3e-3, betas=(0.9, 0.95), weight_decay=0.05)
        g = torch.Generator().manual_seed(SEED)
        prompt_len = len(encode(PROMPT))
        t0 = time.time()
        last = None
        n = len(train_recs)
        steps = 400
        from images import batch
        for step in range(1, steps + 1):
            ix = torch.randint(0, n, (16,), generator=g).tolist()
            recs = [train_recs[i] for i in ix]
            imgs = batch(recs, 64)
            ids = [torch.tensor(encode(PROMPT + caption(r)), dtype=torch.long) for r in recs]
            T = max(s.shape[0] for s in ids)
            pad = torch.zeros(16, T, dtype=torch.long)
            for i, s in enumerate(ids):
                pad[i, :s.shape[0]] = s
            loss, _, _ = model(imgs, pad, targets=pad, prompt_len=prompt_len)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last = float(loss.item())
            if step == 1 or step % 80 == 0 or step == steps:
                log(f"freeze-encoder step {step:4d}  loss {last:.4f}  ({time.time()-t0:.0f}s)")
        path = str(Path(__file__).resolve().parent / "artifacts" / "try-freeze.pt")
        torch.save({"model": model.state_dict(), "name": "try-freeze"}, path)
        gnd = grade(model, test_recs, log=log)
        log(f"freeze-encoder exact {gnd['exact']:.3f}  lesion {gnd['lesion']:.3f}  final_loss {last:.4f}")
        return {"path": path, "final_loss": last, "grade": {k: v for k, v in gnd.items() if k != "rows"}}

    cached("try-freeze-encoder", _freeze)

    def _patch16(log):
        sizes = (32, 64, 128, 256)
        rows = []
        for s in sizes:
            n = our_tokens(s, 16)
            rows.append({"size": s, "patch": 16, "tokens": n})
            log(f"patch16 size {s}  tokens {n}")
        # A 64px plate at patch 8 is 64 visual tokens; at patch 16 it is 16.
        log("patch 16 at 64px is 16 visual tokens; the lab default, patch 8, is 64")
        return {"rows": rows}

    cached("try-patch16", _patch16)

    def _noproj(log):
        # Deliberate misuse: skip the projector and feed vision-width tokens if dims match,
        # otherwise zero the projection (identity-untrained / broken alignment).
        r = results()
        model, _ = load_model(r["train-grounded"]["value"]["path"])
        # Zero the projector: visual tokens land in the wrong subspace.
        with torch.no_grad():
            model.projector.weight.zero_()
        g = grade(model, test_recs, log=log)
        log(f"zero-projector exact {g['exact']:.3f}  lesion_fp {g['lesion_fp_rate']:.3f}")
        return {k: v for k, v in g.items() if k != "rows"}

    cached("try-zero-projector", _noproj)
    print("done try_its")


if __name__ == "__main__":
    main()
