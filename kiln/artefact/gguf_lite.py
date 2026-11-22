"""A teaching container for converted, then quantised, weights.

The file starts with the four-byte magic KGGF (Kiln GGUF), not GGUF, so a
llama.cpp loader will refuse it rather than misread a layout that is not
byte-identical to llama.cpp. Metadata is a JSON header; tensor payloads are
raw fp32 or packed K-quant reconstructions stored alongside a documented
dtype name. Chapter 54's pipeline script will call llama-quantize if it is
on PATH, and falls back to this writer otherwise.
"""
from __future__ import annotations
import json, struct
from pathlib import Path
import torch

MAGIC = b"KGGF"
VERSION = 1
ALIGN = 32


def _pad(n, align=ALIGN):
    return (align - (n % align)) % align


# [listing: gguf-header]
def _write_prefix(f, header):
    """Magic KGGF, version, and a JSON header; llama.cpp will refuse the file."""
    head = json.dumps(header, separators=(",", ":")).encode()
    f.write(MAGIC)
    f.write(struct.pack("<I", VERSION))
    f.write(struct.pack("<Q", len(head)))
    f.write(head)
    f.write(b"\x00" * _pad(12 + len(head)))
    return 12 + len(head)
    # [/listing]


def write(path, tensors, metadata=None):
    """Write a teaching container. tensors is name -> (tensor, dtype_name)."""
    meta = dict(metadata or {})
    names = list(tensors)
    header = {"version": VERSION, "tensors": [], "metadata": meta}
    blobs = []
    offset = 0
    for name in names:
        ten, dtype = tensors[name]
        t = ten.detach().contiguous().float().cpu()
        raw = t.numpy().tobytes()
        header["tensors"].append({
            "name": name, "dtype": dtype, "shape": list(t.shape),
            "nbytes": len(raw), "offset": offset,
        })
        blobs.append(raw)
        offset += len(raw) + _pad(len(raw))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        _write_prefix(f, header)
        for raw in blobs:
            f.write(raw)
            f.write(b"\x00" * _pad(len(raw)))
    return path.stat().st_size


def read(path):
    path = Path(path)
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != MAGIC:
            raise ValueError(f"bad magic {magic!r}, expected {MAGIC!r}")
        ver, = struct.unpack("<I", f.read(4))
        n, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n).decode())
        f.read(_pad(12 + n))
        tensors = {}
        data_start = f.tell()
        for info in header["tensors"]:
            f.seek(data_start + info["offset"])
            raw = f.read(info["nbytes"])
            t = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone()
            tensors[info["name"]] = (t.reshape(info["shape"]), info["dtype"])
    return tensors, header.get("metadata", {}), path.stat().st_size


def file_bytes(path):
    return Path(path).stat().st_size
