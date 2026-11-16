"""Shared helpers for the Chapter 21 lab: Pythia-14M, Juno Scribe, short CPU runs."""
import copy, gc, hashlib, json, math, os, random, sys, warnings
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from kiln import ROOT, scribe
from kiln.train import sft, hparams as hp
from kiln.train.monitor import inspect
sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(1)

RES = ROOT / "ch21" / "results.json"
BASE = "EleutherAI/pythia-14m"
TRAIN, TEST = scribe.splits()
STEPS, N_TRAIN, N_EVAL, MB, ACCUM = 16, 128, 16, 4, 2
LR, LR_LORA, WARM, CLIP = 3e-4, 3e-3, 3, 1.0
VOCAB = 50304
TARGETS = ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]

# A second, prefix-stable template that a hurried script might swap in at generate time.
# [listing: wrong-template]
ALPACA = ("{% for m in messages %}"
          "{% if m['role'] == 'system' %}{{ m['content'] + '\\n\\n' }}"
          "{% elif m['role'] == 'user' %}{{ '### Instruction:\\n' + m['content'] + '\\n\\n' }}"
          "{% elif m['role'] == 'assistant' %}{{ '### Response:\\n' + m['content'] + eos_token + '\\n' }}"
          "{% endif %}{% endfor %}"
          "{% if add_generation_prompt %}{{ '### Response:\\n' }}{% endif %}")
# [/listing]


def results():
    return json.loads(RES.read_text()) if RES.exists() else {}


def cached(key, fn):
    r = results()
    if key in r:
        for l in r[key]["log"]:
            print(l)
        return r[key]["value"]
    lines = []
    def log(s):
        print(s)
        lines.append(s)
    v = fn(log)
    r = results()
    r[key] = {"log": lines, "value": v}
    RES.write_text(json.dumps(r, indent=1))
    return v


def release(*objs):
    for o in objs:
        del o
    gc.collect()


def template_hash(text):
    return hashlib.sha256((text or "").encode()).hexdigest()[:12]


def keys_of(examples):
    return [e["dictation"] + "\n" + e["record"] for e in examples]


def overlap(train, val):
    s = set(keys_of(train))
    n = sum(1 for k in keys_of(val) if k in s)
    return n, n / max(1, len(val))


def tokenise_rows(tok, examples, mask="completion"):
    rows = [sft.tokenise(tok, scribe.messages(e)) for e in examples]
    if mask == "all":
        for r in rows:
            r["completion_mask"] = [1] * len(r["input_ids"])
    return rows


def make_batches(rows, pad, mb, n_steps, accum, seed=0):
    """Pre-build the exact micro-batches a run will consume, so a resume can
    pick up at a given step without depending on DataLoader cursor state."""
    g = torch.Generator()
    g.manual_seed(seed)
    usable = len(rows) - (len(rows) % mb)
    pool = rows[:usable]
    needed = n_steps * accum
    idx = []
    while len(idx) < needed * mb:
        idx.extend(torch.randperm(usable, generator=g).tolist())
    out = []
    for i in range(needed):
        sl = idx[i * mb:(i + 1) * mb]
        out.append(hp.collate([pool[j] for j in sl], pad))
    return out


# [listing: snapshot]
def snapshot(model, opt, step):
    """Weights, optimiser, step and RNG: everything a resume needs."""
    return dict(step=step,
                model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                opt=copy.deepcopy(opt.state_dict()),
                rng=torch.get_rng_state(), py=random.getstate())
# [/listing]


def restore(model, opt, snap, load_opt=True, load_rng=True):
    model.load_state_dict(snap["model"])
    if load_opt:
        opt.load_state_dict(snap["opt"])
    if load_rng:
        torch.set_rng_state(snap["rng"])
        random.setstate(snap["py"])
    return int(snap["step"])


def adapter_init(model):
    return {n: p.detach().cpu().clone()
            for n, p in model.named_parameters() if "lora_" in n}


def adapter_stats(model, init, last_grad=True):
    delta = 0.0
    gmax = 0.0
    n = 0
    for name, p in model.named_parameters():
        if "lora_" not in name:
            continue
        n += p.numel()
        if name in init:
            delta += float((p.detach().cpu() - init[name]).float().pow(2).sum())
        if last_grad and p.grad is not None:
            gmax = max(gmax, float(p.grad.detach().abs().max()))
    return dict(adapter_delta=math.sqrt(delta), adapter_grad_max=gmax, adapter_n=n)


@torch.no_grad()
def heldout_loss(model, rows, pad, mb=8):
    model.eval()
    tot = ntok = 0.0
    for i in range(0, len(rows), mb):
        batch = hp.collate(rows[i:i + mb], pad)
        loss, cm = hp.token_losses(model, batch)
        tot += float((loss * cm).sum())
        ntok += float(cm.sum())
    model.train()
    return tot / max(ntok, 1.0)


def evaluate(model, tok, log, examples=None, n=N_EVAL, tag=""):
    examples = list(examples if examples is not None else TEST[:n])
    model.eval()
    outs = sft.generate(model, tok, [scribe.messages(e, False) for e in examples])
    g = [scribe.grade(o[0], e["record"]) for o, e in zip(outs, examples)]
    s = scribe.summarise(g)
    s["stopped"] = round(sum(o[2] for o in outs) / len(outs), 3)
    s["mean_new_tokens"] = round(sum(o[1] for o in outs) / len(outs), 1)
    prefix = f"{tag} " if tag else ""
    log(prefix + "  ".join(f"{k} {v}" for k, v in s.items()))
    sample = outs[0][0][:160] if outs else ""
    if tag:
        log(f"{tag} sample: {sample!r}")
    else:
        log("sample: " + repr(sample))
    return s, outs


def apply_peft(model, r=16, alpha=32, dropout=0.0):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                     task_type="CAUSAL_LM", target_modules=list(TARGETS))
    return get_peft_model(model, cfg)


def train_loop(model, opt, batches, *, start, n_steps, total, lr, warmup, sched,
               clip, scale, accum, on_step=None, skip_step=None, stop_nonfinite=True):
    """Run `n_steps` updates starting at 0-based `start`. Logs every step."""
    hist = []
    last_grad_max = 0.0
    for step in range(start, start + n_steps):
        hp.apply_lr(opt, hp.lr_at(step, total, lr, warmup, sched))
        opt.zero_grad(set_to_none=True)
        parts = []
        for j in range(accum):
            batch = batches[step * accum + j]
            parts.append(hp.token_losses(model, batch))
        loss, raw, denom = hp.scaled_loss(parts, scale)
        rec = dict(step=step + 1, loss=None, raw=float(raw) if _ok(raw) else None,
                   denom=float(denom) if _ok(denom) else None,
                   lr=float(opt.param_groups[0]["lr"]), grad=None,
                   finite=False)
        if not torch.isfinite(loss):
            rec["loss"] = float("nan")
            rec["grad"] = float("nan")
            hist.append(rec)
            if stop_nonfinite:
                break
            continue
        loss.backward()
        pre = hp.grad_norm(model)
        rec["grad"] = pre
        rec["loss"] = float(loss.detach())
        rec["finite"] = True
        last_grad_max = 0.0
        for p in model.parameters():
            if p.grad is not None:
                last_grad_max = max(last_grad_max, float(p.grad.detach().abs().max()))
        if skip_step is not None and skip_step(step + 1, rec, model):
            opt.zero_grad(set_to_none=True)
            rec["skipped"] = True
            hist.append(rec)
            if on_step is not None:
                on_step(step + 1, rec, model)
            continue
        if clip and clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        hist.append(rec)
        if on_step is not None and on_step(step + 1, rec, model):
            break
    return hist, last_grad_max


def _ok(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def compact(hist):
    """JSON-safe history."""
    out = []
    for h in hist:
        rec = dict(h)
        for k in ("loss", "raw", "denom", "lr", "grad"):
            if k in rec and rec[k] is not None:
                v = rec[k]
                rec[k] = None if not _ok(v) else float(v)
        out.append(rec)
    return out


def format_hist(hist):
    def fmt(h, key, prec):
        v = h.get(key)
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            return "nan"
        return f"{v:.{prec}f}" if key != "lr" else f"{v:.2e}"
    loss = " ".join(f"{h['step']}:{fmt(h,'loss',3)}" for h in hist)
    lr = " ".join(f"{h['step']}:{fmt(h,'lr',2)}" for h in hist)
    grad = " ".join(f"{h['step']}:{fmt(h,'grad',2)}" for h in hist)
    return loss, lr, grad


def alerts_log(log, run, **kwargs):
    alerts = inspect(run, **kwargs)
    if not alerts:
        log("monitor: no alerts")
    else:
        for a in alerts:
            log("monitor: " + a.line())
    return [dict(kind=a.kind, step=a.step, message=a.message, details=a.details)
            for a in alerts]


def new_model(peft=False, alpha=32, r=16):
    model, tok = sft.load(BASE)
    if peft:
        model = apply_peft(model, r=r, alpha=alpha)
    return model, tok


def run_scribe(log, *, title, n=N_TRAIN, steps=STEPS, mb=MB, accum=ACCUM, lr=LR,
               warmup=WARM, sched="cosine", clip=CLIP, seed=0, scale="token",
               peft=False, alpha=32, mask="completion",
               eval_examples=None, infer_template=None, train_template=None,
               val_examples=None, true_val_examples=None, val_every=4,
               spike_at=None, skip_spikes=False, spike_factor=2.5,
               stop_nonfinite=True, do_eval=True, extra=None):
    """One short Scribe run with optional injections. Returns a JSON-safe dict."""
    log(f"== {title} ==")
    random.seed(seed)
    torch.manual_seed(seed)
    model, tok = new_model(peft=peft, alpha=alpha)
    train_ex = TRAIN[:n]
    rows = tokenise_rows(tok, train_ex, mask=mask)
    batches = make_batches(rows, tok.pad_token_id, mb, steps, accum, seed=seed)
    if spike_at:
        # Replace the micro-batches of that 1-based step with randomised labels.
        s0 = spike_at - 1
        for j in range(accum):
            batches[s0 * accum + j] = scramble(batches[s0 * accum + j], VOCAB,
                                               seed=seed + 100 + j)
    init = adapter_init(model) if peft else {}
    opt = hp.make_optim(model, "adamw", lr, 0.0)
    tmpl = train_template if train_template is not None else tok.chat_template
    tok.chat_template = tmpl
    val_rows = tokenise_rows(tok, val_examples, mask=mask) if val_examples else None
    true_rows = tokenise_rows(tok, true_val_examples, mask=mask) if true_val_examples else None
    val_curve = []

    def on_step(step, rec, model_):
        if val_rows is not None and (step % val_every == 0 or step == 1 or step == steps):
            vl = heldout_loss(model_, val_rows, tok.pad_token_id)
            tl = heldout_loss(model_, true_rows, tok.pad_token_id) if true_rows is not None else None
            val_curve.append(dict(step=step, train=rec["loss"], val=vl, true_val=tl))
            if tl is None:
                log(f"  step {step:2d}  train {rec['loss']:.3f}  val {vl:.3f}")
            else:
                log(f"  step {step:2d}  train {rec['loss']:.3f}  val {vl:.3f}  true_val {tl:.3f}")
        return False

    skip_fn = None
    if skip_spikes:
        seen = []
        def skip_fn(step, rec, model_):
            loss = rec.get("loss")
            if loss is None or not _ok(loss) or step <= WARM:
                if _ok(loss):
                    seen.append(float(loss))
                return False
            recent = seen[-5:] or seen
            mid = sorted(recent)[len(recent) // 2] if recent else 0.0
            fire = mid > 0 and float(loss) > spike_factor * mid
            seen.append(float(loss))
            if fire:
                log(f"  skip step {step}: loss {float(loss):.3f} > {spike_factor:g}x median {mid:.3f}")
            return fire

    hist, last_gmax = train_loop(
        model, opt, batches, start=0, n_steps=steps, total=steps, lr=lr,
        warmup=warmup, sched=sched, clip=clip, scale=scale, accum=accum,
        on_step=on_step if (val_rows is not None or True) else None,
        skip_step=skip_fn, stop_nonfinite=stop_nonfinite)
    # always attach on_step for val; harmless if no val set
    loss_s, lr_s, grad_s = format_hist(hist)
    log("loss " + loss_s)
    log("lr   " + lr_s)
    log("grad " + grad_s)
    stats = adapter_stats(model, init) if peft else {}
    if peft:
        # last_gmax over all params is less useful than adapter-only; recompute
        stats = adapter_stats(model, init)
        # If the last step was skipped or zero_grad already ran, grad may be None.
        # Use hist: we record adapter_grad_max after the last backward, before skip.
        if stats["adapter_grad_max"] == 0.0:
            stats["adapter_grad_max"] = last_gmax if peft else 0.0
        log(f"adapter L2 delta {stats['adapter_delta']:.6e}  "
            f"max |grad| {stats['adapter_grad_max']:.6e}  n {stats['adapter_n']}")

    score = None
    score_train_tmpl = None
    infer_tmpl = infer_template if infer_template is not None else tmpl
    if do_eval:
        saved = tok.chat_template
        tok.chat_template = infer_tmpl
        score, outs = evaluate(model, tok, log, examples=eval_examples or TEST[:N_EVAL],
                               tag="infer")
        if infer_tmpl != tmpl:
            tok.chat_template = tmpl
            score_train_tmpl, _ = evaluate(model, tok, log,
                                           examples=eval_examples or TEST[:N_EVAL],
                                           tag="train-tmpl")
        tok.chat_template = saved

    ov_n = ov_f = None
    if val_examples is not None:
        ov_n, ov_f = overlap(train_ex, val_examples)
        log(f"overlap {ov_n}/{len(val_examples)}  frac {ov_f:.3f}")

    run = dict(
        title=title, hist=compact(hist), steps=steps, mb=mb, accum=accum, lr=lr,
        scale=scale, clip=clip, peft=peft, alpha=alpha if peft else None,
        vocab_size=VOCAB, n_train=n, mask=mask,
        train_template=tmpl, infer_template=infer_tmpl,
        train_template_hash=template_hash(tmpl),
        infer_template_hash=template_hash(infer_tmpl),
        adapter_delta=stats.get("adapter_delta"),
        adapter_grad_max=stats.get("adapter_grad_max"),
        adapter_n=stats.get("adapter_n"),
        score=score, score_train_tmpl=score_train_tmpl,
        val_curve=val_curve, overlap_n=ov_n, overlap_frac=ov_f,
        finite=all(h.get("finite", _ok(h.get("loss"))) for h in hist),
        first_loss=_first_finite(hist), last_loss=_last_reported(hist),
    )
    if extra:
        run.update(extra)
    run["alerts"] = alerts_log(log, run)
    release(model, opt, batches, rows)
    return run


def _first_finite(hist):
    for h in hist:
        if h.get("loss") is not None and _ok(h["loss"]):
            return float(h["loss"])
    return None


def _last_reported(hist):
    if not hist:
        return None
    v = hist[-1].get("loss")
    return float(v) if v is not None and _ok(v) else None


def scramble(batch, vocab, seed=0):
    """Randomise completion-token ids, leaving the prompt and the mask alone."""
    b = {k: v.clone() for k, v in batch.items()}
    g = torch.Generator()
    g.manual_seed(seed)
    rnd = torch.randint(0, vocab, b["input_ids"].shape, generator=g)
    m = b["completion_mask"].bool()
    b["input_ids"] = torch.where(m, rnd, b["input_ids"])
    return b
