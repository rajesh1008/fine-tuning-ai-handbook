"""Training memory budget you can compute before you launch (Chapter 20).

Builds on kiln.vram (Chapter 8) and the 70B envelope (Chapter 19). The
calculator shards weights, gradients and optimiser state the way ZeRO / FSDP
do, keeps mixed-precision master weights explicit, and estimates activations
with a term you can replace by a measurement from saved-tensor hooks.
MIT licence (c) Rajesh Ranjan Mahapatra.
"""
from dataclasses import dataclass

GI = 1024 ** 3
MI = 1024 ** 2
BYTES = dict(fp32=4, fp16=2, bf16=2, fp8=1, nf4=0.5, int8=1)

# GPT-NeoX-style MLP width, used when the caller does not pass `intermediate`.
MLP_MULT = 4


def _shard(bytes_, world, stage, kind):
    """ZeRO/FSDP sharding: stage 1 shards the optimiser, 2 adds grads, 3 adds weights."""
    if world <= 1 or stage <= 0:
        return bytes_
    if kind == "optimiser" and stage >= 1:
        return bytes_ / world
    if kind == "grads" and stage >= 2:
        return bytes_ / world
    if kind == "weights" and stage >= 3:
        return bytes_ / world
    return bytes_


# [listing: activations]
def activation_bytes(batch, seq, hidden, layers, heads, elem=4,
                     checkpointing=True, flash=True, intermediate=None,
                     vocab=0, fused_ce=True):
    """Peak activation bytes for one micro-batch of a decoder-only stack."""
    h = batch * seq * hidden * elem
    mid = batch * seq * (intermediate or MLP_MULT * hidden) * elem
    scores = 0 if flash else batch * heads * seq * seq * elem
    logits = 0 if (fused_ce or vocab <= 0) else batch * seq * vocab * elem
    if checkpointing:
        # One residual-stream checkpoint per layer, plus embeddings and logits policy.
        return layers * h + h + logits
    # Full autograd: residual, norms, QKV, attention output, MLP mid, optional scores.
    per = 2 * h + 3 * h + h + mid + scores
    return layers * per + h + logits
# [/listing]


def _trainable(params, trainable, lora_frac):
    trainable = params if trainable is None else trainable
    if lora_frac != 1.0 and trainable == params:
        trainable = int(trainable * lora_frac)
    return trainable


def _optimizer_bytes(trainable, optimizer, mixed, forget):
    """AdamW keeps two fp32 moments (8 B). Mixed precision adds an fp32 master."""
    if optimizer == "adamw":
        opt = trainable * 8
    elif optimizer == "adamw8bit":
        opt = trainable * 1.25
    elif optimizer == "sgd":
        opt = 0
    else:
        raise ValueError(optimizer)
    master = trainable * 4 if mixed else 0
    return (0, 0) if forget else (opt, master)


# [listing: pack]
def pack_bill(weights, grads, optimiser, activations, overhead=0.10):
    """Assemble a per-rank bill. Activations are not sharded by ZeRO."""
    parts = dict(weights=weights, grads=grads, optimiser=optimiser, activations=activations)
    raw = sum(parts.values())
    parts["total_no_overhead"] = raw
    parts["total"] = raw * (1.0 + overhead)
    return parts, {k: v / GI for k, v in parts.items()}
# [/listing]


def budget(params, hidden, layers, heads, seq, batch, trainable=None,
           param_dtype="fp32", grad_dtype=None, mixed=False, optimizer="adamw",
           checkpointing=True, flash=True, fused_ce=True, vocab=0,
           intermediate=None, world=1, zero_stage=0, overhead=0.10,
           lora_frac=1.0, act_bytes=None, forget_optimizer=False):
    """Return a component bill in bytes (and GiB) for one rank."""
    tr = _trainable(params, trainable, lora_frac)
    pb, gb = BYTES[param_dtype], BYTES[grad_dtype or param_dtype]
    opt, master = _optimizer_bytes(tr, optimizer, mixed, forget_optimizer)
    acts = act_bytes if act_bytes is not None else activation_bytes(
        batch, seq, hidden, layers, heads, elem=gb, checkpointing=checkpointing,
        flash=flash, intermediate=intermediate, vocab=vocab, fused_ce=fused_ce)
    parts, gib = pack_bill(_shard(params * pb, world, zero_stage, "weights"),
                           _shard(tr * gb, world, zero_stage, "grads"),
                           _shard(opt + master, world, zero_stage, "optimiser"),
                           acts, overhead)
    return dict(bytes=parts, gib=gib,
                params=params, trainable=tr, world=world, zero_stage=zero_stage,
                param_dtype=param_dtype, mixed=mixed, checkpointing=checkpointing,
                flash=flash, fused_ce=fused_ce, seq=seq, batch=batch, overhead=overhead)


@dataclass
class ModelSpec:
    name: str
    params: int
    layers: int
    hidden: int
    heads: int
    vocab: int = 0
    intermediate: int = 0


PYTHIA_14M = ModelSpec("EleutherAI/pythia-14m", 14_067_712, 6, 128, 4,
                       vocab=50_304, intermediate=512)
# A 70B dense stand-in in the Llama-2 / Llama-3 70B shape, same as Chapter 19.
LLAMA_70B = ModelSpec("70B", 70_000_000_000, 80, 8192, 64,
                      vocab=32_000, intermediate=28672)


def for_model(spec, **kw):
    kw.setdefault("params", spec.params)
    kw.setdefault("hidden", spec.hidden)
    kw.setdefault("layers", spec.layers)
    kw.setdefault("heads", spec.heads)
    kw.setdefault("vocab", spec.vocab)
    if spec.intermediate:
        kw.setdefault("intermediate", spec.intermediate)
    return budget(**kw)


def zero_table(spec, worlds=(1, 2, 4, 8), stages=(0, 1, 2, 3), **kw):
    """Per-rank totals in GiB for a grid of world sizes and ZeRO stages."""
    rows = []
    for w in worlds:
        for s in stages:
            b = for_model(spec, world=w, zero_stage=s, **kw)
            rows.append(dict(world=w, stage=s, total_gib=b["gib"]["total"],
                             weights=b["gib"]["weights"], grads=b["gib"]["grads"],
                             optimiser=b["gib"]["optimiser"],
                             activations=b["gib"]["activations"]))
    return rows


def compare(predicted_bytes, measured_bytes):
    """Relative error of a predicted bill against a measurement, per component."""
    out = {}
    for k, meas in measured_bytes.items():
        pred = predicted_bytes.get(k)
        if pred is None or meas is None:
            continue
        err = abs(pred - meas) / meas if meas else (0.0 if pred == 0 else float("inf"))
        out[k] = dict(predicted=pred, measured=meas, rel_err=err,
                      abs_err=pred - meas)
    return out
