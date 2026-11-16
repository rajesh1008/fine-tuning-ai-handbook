"""Data-parallel Scribe on the CPU with gloo: one process, DDP, and FSDP.

The box has no CUDA GPU. All collectives use the gloo backend. The 14M model
is trained for a short, comparable run on 1 and 2 processes so the losses can
be checked against each other. Throughput against process count (1, 2, 4) is
measured on a tiny randomly-initialised decoder so four processes fit in RAM
alongside other work on the box; the 14M 2-process rate is recorded as well.
"""
import argparse, json, os, socket, sys, time, traceback
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

STEPS_MATCH = 8
MB_GLOBAL = 4
TINY = dict(vocab=1024, hidden=64, layers=2, heads=4)
DATA = ROOT / "ch20" / "_batches.pt"
OUT = ROOT / "ch20" / "_dist.json"


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    return p


def prepare_batches():
    """Tokenise a fixed Scribe slice once, in the parent, for every worker to reuse."""
    from common import clone_base, one_batch
    model, tok = clone_base()
    del model
    # 8 steps x 4 examples, plus a little slack
    batch, rows = one_batch(tok, n=128, start=0, max_length=192)
    torch.save(dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    completion_mask=batch["completion_mask"]), DATA)
    return tuple(batch["input_ids"].shape)


def load_slice(rank, world, step, mb_global=MB_GLOBAL):
    blob = torch.load(DATA, map_location="cpu", weights_only=True)
    start = step * mb_global
    end = start + mb_global
    ids, am, cm = blob["input_ids"][start:end], blob["attention_mask"][start:end], blob["completion_mask"][start:end]
    per = mb_global // world
    lo, hi = rank * per, (rank + 1) * per
    return {"input_ids": ids[lo:hi], "attention_mask": am[lo:hi], "completion_mask": cm[lo:hi]}


# [listing: tiny]
class TinyDecoder(nn.Module):
    """A small decoder so 4 CPU processes can be timed without filling RAM."""

    def __init__(self, vocab=1024, hidden=64, layers=2, heads=4, seq=64):
        super().__init__()
        self.tok = nn.Embedding(vocab, hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, 4 * hidden, dropout=0.0,
                                           batch_first=True, activation="gelu")
        self.stack = nn.TransformerEncoder(layer, layers)
        self.lm = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids, attention_mask=None):
        x = self.tok(input_ids)
        x = self.stack(x)
        return self.lm(x)
# [/listing]


def token_mean_loss(logits, batch):
    # logits: (B, T, V) or a model output
    if not torch.is_tensor(logits):
        logits = logits.logits
    ids, cm = batch["input_ids"], batch["completion_mask"]
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        ids[:, 1:].reshape(-1), reduction="none").view(ids.size(0), -1)
    m = cm[:, 1:].float()
    return (loss * m).sum() / m.sum().clamp(min=1)


def wrap(model, kind, world):
    if kind == "ddp":
        return torch.nn.parallel.DistributedDataParallel(model)
    if kind in ("fsdp", "fsdp_grad"):
        # FSDP1 (FullyShardedDataParallel) refuses to run on a CPU-only box
        # in this PyTorch: it raises "FSDP needs a non-CPU accelerator device".
        # FSDP2 (fully_shard + DeviceMesh("cpu")) does run on gloo, so that
        # is what the lab measures. fsdp_grad uses the same API; there is no
        # SHARD_GRAD_OP switch on fully_shard, so we only vary resharding.
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard
        mesh = init_device_mesh("cpu", (world,))
        reshard = kind == "fsdp"   # FULL_SHARD-style: free params after forward
        children = list(model.modules())
        # Wrap transformer blocks first, then the root, matching the usual recipe.
        for mod in children:
            name = type(mod).__name__
            if name in ("GPTNeoXLayer", "TransformerEncoderLayer"):
                fully_shard(mod, mesh=mesh, reshard_after_forward=reshard)
        fully_shard(model, mesh=mesh, reshard_after_forward=reshard)
        return model
    return model


def local_param_bytes(model):
    seen, n = set(), 0
    for p in model.parameters():
        local = p
        try:
            from torch.distributed.tensor import DTensor
            if isinstance(p, DTensor):
                local = p.to_local()
        except Exception:
            pass
        try:
            ptr = local.untyped_storage().data_ptr()
            nb = local.untyped_storage().nbytes()
        except Exception:
            ptr, nb = local.data_ptr(), local.numel() * local.element_size()
        if ptr in seen:
            continue
        seen.add(ptr)
        n += nb
    return n


def run_worker(rank, world, kind, steps, port, model_kind, seq, mb_global, result_path):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        torch.manual_seed(0)
        if model_kind == "pythia":
            from common import clone_base
            model, _ = clone_base()
        else:
            model = TinyDecoder(**TINY)
            torch.manual_seed(0)
            # re-seed after construct so init is identical across ranks
            for p in model.parameters():
                torch.manual_seed(0)
            # actually make init identical: broadcast later
            model = TinyDecoder(**TINY)
        model.train()
        if world > 1:
            # identical start: rank 0 broadcasts every parameter
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
        model = wrap(model, kind, world)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
        shard = local_param_bytes(model)
        losses, tokens, t0 = [], 0, time.time()
        # warmup not timed separately; we also record a timed window after step 1
        t_mid = None
        for step in range(steps):
            if model_kind == "pythia":
                batch = load_slice(rank, world, step, mb_global)
            else:
                g = torch.Generator().manual_seed(step)
                # same global batch, split by rank
                ids = torch.randint(0, TINY["vocab"], (mb_global, seq), generator=g)
                per = mb_global // world
                lo, hi = rank * per, (rank + 1) * per
                ids = ids[lo:hi]
                batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                             completion_mask=torch.ones_like(ids))
            opt.zero_grad(set_to_none=True)
            out = model(batch["input_ids"], attention_mask=batch.get("attention_mask"))
            loss = token_mean_loss(out, batch)
            loss.backward()
            opt.step()
            red = loss.detach().clone()
            dist.all_reduce(red, op=dist.ReduceOp.SUM)
            red = red / world
            losses.append(float(red))
            tokens += batch["input_ids"].numel() * world  # will overcount if we sum later
            if step == 0:
                t_mid = time.time()
        # tokens: each rank counted world * local = global, then we must not sum across ranks
        t1 = time.time()
        rec = dict(rank=rank, kind=kind, world=world, model=model_kind,
                   losses=losses, shard_bytes=shard,
                   secs=t1 - t0, secs_steady=t1 - t_mid if t_mid else t1 - t0,
                   tokens_local=int(batch["input_ids"].numel()) * steps,
                   tokens_global=int(mb_global * (seq if model_kind != "pythia"
                                                  else load_slice(0, 1, 0, mb_global)["input_ids"].shape[1]) * steps)
                   if False else None)
        # fill tokens_global properly
        if model_kind == "pythia":
            seq_used = int(load_slice(0, 1, 0, mb_global)["input_ids"].shape[1])
        else:
            seq_used = seq
        rec["tokens_global"] = int(mb_global * seq_used * steps)
        rec["tokens_steady"] = int(mb_global * seq_used * max(0, steps - 1))
        rec["seq"] = seq_used
        rec["mb_global"] = mb_global
        if rank == 0:
            Path(result_path).write_text(json.dumps(rec))
    finally:
        dist.destroy_process_group()


def spawn(kind, world, steps, model_kind="pythia", seq=64, mb_global=MB_GLOBAL):
    port = free_port()
    result_path = str(ROOT / "ch20" / f"_r_{kind}_{world}_{model_kind}.json")
    if Path(result_path).exists():
        Path(result_path).unlink()
    if world == 1 and kind in ("ddp", "fsdp", "fsdp_grad"):
        kind_run = "none"
    else:
        kind_run = kind if world > 1 else "none"
    mp.spawn(run_worker, nprocs=world,
             args=(world, kind_run, steps, port, model_kind, seq, mb_global, result_path),
             join=True)
    rec = json.loads(Path(result_path).read_text())
    rec["requested_kind"] = kind
    return rec


def single_pythia_losses(steps=STEPS_MATCH, mb_global=MB_GLOBAL):
    """Same data and optimiser as the distributed run, one process, no wrap."""
    from common import clone_base, LR
    torch.manual_seed(0)
    model, _ = clone_base()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
    losses, t0 = [], time.time()
    t_mid = None
    for step in range(steps):
        batch = load_slice(0, 1, step, mb_global)
        # match the 2-rank recipe: mean of two micro-batch means (micro average)
        # For world=1 we use the global-batch token mean, AND also the micro mean
        # of two halves, so both numbers are on the page.
        mid = mb_global // 2
        b0 = {k: v[:mid] for k, v in batch.items()}
        b1 = {k: v[mid:] for k, v in batch.items()}
        opt.zero_grad(set_to_none=True)
        # Gradient path that matches DDP: mean of the two half-batch means.
        l0 = token_mean_loss(model(b0["input_ids"], attention_mask=b0["attention_mask"]), b0)
        l1 = token_mean_loss(model(b1["input_ids"], attention_mask=b1["attention_mask"]), b1)
        loss = 0.5 * (l0 + l1)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if step == 0:
            t_mid = time.time()
    seq = int(batch["input_ids"].shape[1])
    return dict(kind="single", world=1, model="pythia", losses=losses,
                secs=time.time() - t0, secs_steady=(time.time() - t_mid) if t_mid else None,
                tokens_global=mb_global * seq * steps,
                tokens_steady=mb_global * seq * max(0, steps - 1),
                shard_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
                seq=seq, mb_global=mb_global)


def main():
    # This script is imported by report and also run as a lab step.
    # Heavy work is cached by the caller via common.cached; when run
    # directly we just print.
    from common import cached, MI

    def body(log):
        log("== prepare-batches ==")
        shape = prepare_batches()
        log(f"stored Scribe batches shape {tuple(int(x) for x in shape)} at {DATA}")
        log("== fsdp1-cpu-probe ==")
        try:
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
            import torch.nn as _nn
            FSDP(_nn.Linear(4, 4))
            log("FSDP1 accepted a CPU module (unexpected on this box)")
        except Exception as e:
            log(f"FSDP1 refused CPU: {type(e).__name__}: {e}")
        log("== single-pythia ==")
        single = single_pythia_losses()
        log("single losses " + " ".join(f"{i+1}:{v:.6f}" for i, v in enumerate(single["losses"])))
        log(f"single  secs {single['secs']:.2f}  shard {single['shard_bytes']/MI:.3f} MiB")
        recs = {"single": single}
        for kind, world in (("ddp", 2), ("fsdp", 2), ("fsdp_grad", 2)):
            tag = f"{kind}-p{world}"
            log(f"== {tag} ==")
            try:
                rec = spawn(kind, world, STEPS_MATCH, model_kind="pythia")
                recs[tag] = rec
                log(f"{tag} losses " + " ".join(f"{i+1}:{v:.6f}" for i, v in enumerate(rec["losses"])))
                diffs = [abs(a - b) for a, b in zip(rec["losses"], single["losses"])]
                log(f"{tag}  max_abs_loss_diff {max(diffs):.6e}  mean_abs {sum(diffs)/len(diffs):.6e}  "
                    f"shard {rec['shard_bytes']/MI:.3f} MiB  secs {rec['secs']:.2f}")
            except Exception as e:
                log(f"{tag} failed: {type(e).__name__}: {e}")
                log(traceback.format_exc().strip().splitlines()[-1])
                recs[tag] = dict(error=f"{type(e).__name__}: {e}")
        # Tiny-model throughput, worlds 1, 2, 4, DDP. Weak scaling: mb_global = 4 * world.
        log("== tiny-scale ==")
        scale = []
        for world in (1, 2, 4):
            mb = 4 * world          # weak scaling: 4 sequences per process
            steps = 12
            try:
                rec = spawn("ddp" if world > 1 else "none", world, steps,
                            model_kind="tiny", seq=64, mb_global=mb)
                tps = rec["tokens_steady"] / rec["secs_steady"] if rec["secs_steady"] else 0.0
                log(f"tiny world {world}  ddp  mb_global {mb}  seq 64  steps {steps}  "
                    f"secs_steady {rec['secs_steady']:.3f}  tok/s {tps:.2f}  "
                    f"shard {rec['shard_bytes']/MI:.3f} MiB")
                scale.append(dict(world=world, mb_global=mb, steps=steps, seq=64,
                                  secs_steady=rec["secs_steady"], toks=rec["tokens_steady"],
                                  tps=tps, shard_bytes=rec["shard_bytes"],
                                  losses=rec["losses"][:4]))
            except Exception as e:
                log(f"tiny world {world} failed: {type(e).__name__}: {e}")
                scale.append(dict(world=world, error=f"{type(e).__name__}: {e}"))
        # Strong scaling: fixed global batch of 8, worlds 1, 2, 4 (4 needs mb 8 divisible).
        log("== tiny-strong ==")
        strong = []
        for world in (1, 2, 4):
            mb = 8
            if mb % world:
                log(f"tiny strong world {world} skipped (mb {mb} not divisible)")
                continue
            steps = 12
            try:
                rec = spawn("ddp" if world > 1 else "none", world, steps,
                            model_kind="tiny", seq=64, mb_global=mb)
                tps = rec["tokens_steady"] / rec["secs_steady"] if rec["secs_steady"] else 0.0
                log(f"tiny strong world {world}  mb_global {mb}  secs_steady {rec['secs_steady']:.3f}  "
                    f"tok/s {tps:.2f}")
                strong.append(dict(world=world, mb_global=mb, secs_steady=rec["secs_steady"],
                                   toks=rec["tokens_steady"], tps=tps))
            except Exception as e:
                log(f"tiny strong world {world} failed: {type(e).__name__}: {e}")
                strong.append(dict(world=world, error=f"{type(e).__name__}: {e}"))
        # 14M throughput at 1 and 2 processes, short run, weak scaling mb=4*world
        log("== pythia-scale ==")
        pscale = []
        for world in (1, 2):
            mb = 4 * world
            steps = 6
            try:
                if world == 1:
                    rec = spawn("none", 1, steps, model_kind="pythia", mb_global=mb)
                else:
                    rec = spawn("ddp", 2, steps, model_kind="pythia", mb_global=mb)
                tps = rec["tokens_steady"] / rec["secs_steady"] if rec.get("secs_steady") else 0.0
                log(f"pythia world {world}  mb_global {mb}  seq {rec.get('seq')}  "
                    f"secs_steady {rec['secs_steady']:.3f}  tok/s {tps:.2f}")
                pscale.append(dict(world=world, mb_global=mb, secs_steady=rec["secs_steady"],
                                   toks=rec["tokens_steady"], tps=tps, seq=rec.get("seq")))
            except Exception as e:
                log(f"pythia world {world} failed: {type(e).__name__}: {e}")
                pscale.append(dict(world=world, error=f"{type(e).__name__}: {e}"))
        return dict(single=single, dist={k: v for k, v in recs.items() if k != "single"},
                    tiny_weak=scale, tiny_strong=strong, pythia_scale=pscale)
    cached("dist", body)


if __name__ == "__main__":
    main()
