"""Three variations: sequence-length sweep, chunked cross-entropy, and a ZeRO/cost table."""
from common import *
import torch.nn.functional as F
from kiln.train.hparams import token_losses


def seq_sweep(log, seqs=(64, 128, 192, 256, 384), batch=4):
    log("== seq-sweep ==")
    rows = []
    model, tok = clone_base()
    # Keep one model and toggle checkpointing; rebuild between seqs if needed.
    for seq in seqs:
        batch_t = synthetic_batch(tok, batch, seq)
        _, led_f, _, _ = measure_step(clone_base()[0], tok, batch_t, checkpoint=False)
        _, led_c, _, _ = measure_step(clone_base()[0], tok, batch_t, checkpoint=True)
        pred_f = activation_bytes(batch, seq, SPEC.hidden, SPEC.layers, SPEC.heads,
                                  elem=4, checkpointing=False, flash=False,
                                  intermediate=SPEC.intermediate, vocab=SPEC.vocab, fused_ce=False)
        pred_c = activation_bytes(batch, seq, SPEC.hidden, SPEC.layers, SPEC.heads,
                                  elem=4, checkpointing=True, flash=False,
                                  intermediate=SPEC.intermediate, vocab=SPEC.vocab, fused_ce=False)
        # FlashAttention estimate: same formula with scores removed.
        pred_flash = activation_bytes(batch, seq, SPEC.hidden, SPEC.layers, SPEC.heads,
                                      elem=4, checkpointing=False, flash=True,
                                      intermediate=SPEC.intermediate, vocab=SPEC.vocab, fused_ce=False)
        scores = batch * SPEC.heads * seq * seq * 4 * SPEC.layers
        logits = batch * seq * SPEC.vocab * 4
        log(f"seq {seq:3d}  meas full {led_f['bytes']/MI:.2f}  ckpt {led_c['bytes']/MI:.2f}  "
            f"pred full {pred_f/MI:.2f}  pred ckpt {pred_c/MI:.2f}  "
            f"scores {scores/MI:.2f}  logits {logits/MI:.2f}  pred flash {pred_flash/MI:.2f}")
        rows.append(dict(seq=seq, meas_full=led_f["bytes"], meas_ckpt=led_c["bytes"],
                         pred_full=pred_f, pred_ckpt=pred_c, pred_flash=pred_flash,
                         scores=scores, logits=logits, cats_full=led_f["cats"],
                         cats_ckpt=led_c["cats"]))
    return rows


# [listing: chunked-ce]
def chunked_ce(hidden, head, ids, mask, chunk=32):
    """Cross-entropy from hidden states, one time-slice of logits at a time."""
    total = hid = hidden[:, :-1]
    tgt, m = ids[:, 1:], mask[:, 1:].float()
    acc = hid.new_zeros(())
    n = hid.new_zeros(())
    for i in range(0, hid.size(1), chunk):
        logits = head(hid[:, i:i + chunk])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               tgt[:, i:i + chunk].reshape(-1), reduction="none")
        loss = loss.view(tgt.size(0), -1)
        acc = acc + (loss * m[:, i:i + chunk]).sum()
        n = n + m[:, i:i + chunk].sum()
    return acc / n.clamp(min=1)
# [/listing]


def chunk_compare(log, seq=192, batch=4, chunk=32):
    log("== chunked-ce ==")
    torch.manual_seed(0)
    model, tok = clone_base()
    batch_t = synthetic_batch(tok, batch, seq)
    model.train()
    # Path A: full model logits, stock token loss.
    led_a = SavedLedger(model, SPEC.hidden, SPEC.heads, SPEC.vocab)
    with torch.autograd.graph.saved_tensors_hooks(led_a.pack, led_a.unpack):
        loss_a, _ = token_losses(model, batch_t)
        mean_a = (loss_a * batch_t["completion_mask"][:, 1:].float()).sum()
        mean_a = mean_a / batch_t["completion_mask"][:, 1:].float().sum().clamp(min=1)
    mean_a.backward()
    # Path B: hidden states plus chunked lm_head.
    model.zero_grad(set_to_none=True)
    led_b = SavedLedger(model, SPEC.hidden, SPEC.heads, SPEC.vocab)
    with torch.autograd.graph.saved_tensors_hooks(led_b.pack, led_b.unpack):
        hidden = model.gpt_neox(batch_t["input_ids"],
                                attention_mask=batch_t["attention_mask"]).last_hidden_state
        mean_b = chunked_ce(hidden, model.lm_head, batch_t["input_ids"],
                            batch_t["completion_mask"], chunk=chunk)
    mean_b.backward()
    log(f"full logits  saved {led_a.as_dict()['bytes']/MI:.3f} MiB  "
        f"logits_cat {led_a.as_dict()['cats'].get('logits',0)/MI:.3f}  loss {float(mean_a.detach()):.4f}")
    log(f"chunked {chunk}  saved {led_b.as_dict()['bytes']/MI:.3f} MiB  "
        f"logits_cat {led_b.as_dict()['cats'].get('logits',0)/MI:.3f}  loss {float(mean_b.detach()):.4f}")
    log(f"loss abs diff {abs(float(mean_a.detach())-float(mean_b.detach())):.6e}")
    # Path C: backward one time-slice at a time so only one logits tile is live.
    model.zero_grad(set_to_none=True)
    hidden = model.gpt_neox(batch_t["input_ids"],
                            attention_mask=batch_t["attention_mask"]).last_hidden_state
    hid, tgt = hidden[:, :-1], batch_t["input_ids"][:, 1:]
    m = batch_t["completion_mask"][:, 1:].float()
    ntok = m.sum().clamp(min=1)
    peak, last = 0, 0.0
    for i in range(0, hid.size(1), chunk):
        led = SavedLedger(model, SPEC.hidden, SPEC.heads, SPEC.vocab)
        with torch.autograd.graph.saved_tensors_hooks(led.pack, led.unpack):
            logits = model.lm_head(hid[:, i:i + chunk])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   tgt[:, i:i + chunk].reshape(-1), reduction="none")
            piece = (loss.view(tgt.size(0), -1) * m[:, i:i + chunk]).sum() / ntok
        piece.backward(retain_graph=True)
        peak = max(peak, led.as_dict()["bytes"])
        last = last + float(piece.detach())
        del logits, loss, piece, led
    log(f"incremental {chunk}  peak saved {peak/MI:.3f} MiB  loss {last:.4f}")
    return dict(full=led_a.as_dict(), chunked=led_b.as_dict(), chunk=chunk,
                loss_full=float(mean_a.detach()), loss_chunk=float(mean_b.detach()),
                incremental_peak=peak, incremental_loss=last)


def zero_and_cost(log):
    log("== deepspeed-zero3 ==")
    import json as _json
    cfg = _json.loads((ROOT / "configs" / "deepspeed" / "zero3.json").read_text())
    log(f"zero stage {cfg['zero_optimization']['stage']}  bf16 {cfg['bf16']['enabled']}  "
        f"overlap_comm {cfg['zero_optimization']['overlap_comm']}")
    log("== zero-table-70b ==")
    rows = zero_table(LLAMA_70B, worlds=(1, 2, 4, 8), stages=(0, 1, 2, 3),
                      seq=2048, batch=1, param_dtype="bf16", mixed=True,
                      checkpointing=True, flash=True, fused_ce=True, vocab=0, overhead=0.10)
    for r in rows:
        log(f"70B world {r['world']}  ZeRO-{r['stage']}  total {r['total_gib']:.2f} GiB  "
            f"weights {r['weights']:.2f}  grads {r['grads']:.2f}  "
            f"opt {r['optimiser']:.2f}  acts {r['activations']:.2f}")
    log("== cost-estimates ==")
    # Labels are part of the output: nothing here is a measured GPU rate.
    # 1. This box, the 60-step fp32 Scribe run, if already cached.
    R = results()
    tr = (R.get("precision") or {}).get("value") or {}
    tr32 = tr.get("train_fp32") or {}
    secs = tr32.get("secs")
    # Global batch 8, 60 steps, sequence padded to 192 in the SFT loop (max_length=192).
    tokens_lab = 60 * 8 * 192
    if secs:
        tps = tokens_lab / secs
        log(f"lab 14M fp32  steps 60  tokens {tokens_lab}  secs {secs:.1f}  "
            f"tok/s {tps:.2f}  (this CPU box, not a GPU)")
    else:
        tps = None
        log("lab 14M fp32  timing not yet in results.json")
    # 2. Illustrative rented-GPU price, the same $2.20/hour used in Chapter 1.
    price = 2.20
    log(f"price assumption  {price:.2f} USD per GPU-hour  "
        f"(illustrative, same figure as Chapter 1, not a vendor quote)")
    # 3. Published 70B throughput, cited, not measured here.
    # PyTorch blog 'Supercharging Training using float8 and FSDP2', 5 May 2025:
    # 70B bf16 956 tok/s/GPU, float8 1430 tok/s/GPU. Hardware in the companion
    # note for the 1.50x result: 128 H100s. Treated here as a per-GPU rate.
    tps_bf16, tps_fp8 = 956.0, 1430.0
    log(f"cited 70B throughput  bf16 {tps_bf16:.0f} tok/s/GPU  fp8 {tps_fp8:.0f} tok/s/GPU  "
        f"(PyTorch FSDP2+FP8 blog, 5 May 2025; not measured on this box)")
    # 4. A labelled Juniper Scribe job: 3,997 cleaned notes (Chapter 9), 3 epochs,
    # packed to 512 tokens, so the token count is an assumption, not a trace.
    notes, epochs, pack = 3997, 3, 512
    tokens_job = notes * epochs * pack
    log(f"job assumption  {notes} notes x {epochs} epochs x {pack} packed tokens  "
        f"= {tokens_job} tokens  (labelled, not a production trace)")
    def usd(tokens, tps_gpu, price=price):
        hours_per_gpu = tokens / tps_gpu / 3600.0
        # Under linear scaling, cost is independent of the GPU count.
        return hours_per_gpu * price, hours_per_gpu
    for name, tps_gpu in (("bf16", tps_bf16), ("fp8", tps_fp8)):
        cost, hours = usd(tokens_job, tps_gpu)
        log(f"70B {name}  {tokens_job} tokens  {hours:.4f} GPU-hours  "
            f"{cost:.3f} USD  at {price:.2f}/h and {tps_gpu:.0f} tok/s/GPU  "
            f"(linear scaling assumed, cited rate)")
    # 5. QLoRA 70B memory from this chapter's calculator, vs the Chapter 19 envelope.
    q = for_model(LLAMA_70B, seq=2048, batch=1, param_dtype="bf16", mixed=True,
                  trainable=int(70e9 * 0.008), checkpointing=True, flash=True,
                  fused_ce=True, vocab=0, lora_frac=1.0)
    # trainable already set; weights still full bf16 (LoRA, not QLoRA). Redo with nf4? 
    # Keep LoRA and a QLoRA-style 0.5 byte weight as two rows.
    log(f"70B LoRA bill (0.8% trainable, bf16 weights)  {q['gib']['total']:.2f} GiB")
    return dict(zero=rows, tokens_lab=tokens_lab, secs=secs, tps_lab=tps,
                price=price, tps_bf16=tps_bf16, tps_fp8=tps_fp8,
                tokens_job=tokens_job, notes=notes, epochs=epochs, pack=pack,
                cost_bf16=usd(tokens_job, tps_bf16)[0],
                cost_fp8=usd(tokens_job, tps_fp8)[0],
                hours_bf16=usd(tokens_job, tps_bf16)[1],
                hours_fp8=usd(tokens_job, tps_fp8)[1])


def main():
    def body(log):
        rows = seq_sweep(log)
        chunk = chunk_compare(log)
        cost = zero_and_cost(log)
        return dict(seq=rows, chunk=chunk, cost=cost)
    cached("try", body)


if __name__ == "__main__":
    main()
