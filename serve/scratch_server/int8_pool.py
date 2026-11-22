"""Paged KV pool that stores int8 values with a per-token, per-head scale."""
import torch
from .paging import BlockPool


class Int8BlockPool:
    """Same page-table API as BlockPool, with symmetric int8 storage."""

    def __init__(self, n_layers, n_heads, head_dim, block_size=16, n_blocks=256):
        self.block_size, self.n_blocks = block_size, n_blocks
        self.n_layers, self.n_heads, self.head_dim = n_layers, n_heads, head_dim
        sh = (n_blocks, n_layers, n_heads, block_size, head_dim)
        self.k = torch.zeros(sh, dtype=torch.int8)
        self.v = torch.zeros_like(self.k)
        self.k_scale = torch.ones(n_blocks, n_layers, n_heads, block_size)
        self.v_scale = torch.ones_like(self.k_scale)
        self.free = list(range(n_blocks))

    def alloc(self, n_tokens):
        n = (n_tokens + self.block_size - 1) // self.block_size
        if n > len(self.free):
            return None
        return [self.free.pop() for _ in range(n)]

    def release(self, ids):
        self.free.extend(ids)

    def used_blocks(self):
        return self.n_blocks - len(self.free)

    def block_bytes(self):
        data = 2 * self.n_layers * self.n_heads * self.block_size * self.head_dim
        scales = 2 * self.n_layers * self.n_heads * self.block_size * 4
        return data + scales

    def bytes_used(self):
        return self.used_blocks() * self.block_bytes()

    def bytes_reserved(self):
        return self.n_blocks * self.block_bytes()

    # [listing: kv-int8]
    def _quant(self, src):
        scale = src.abs().amax(-1).clamp_min(1e-8) / 127.0
        q = (src / scale.unsqueeze(-1)).round().clamp(-128, 127).to(torch.int8)
        return q, scale

    def _dequant(self, q, scale):
        return q.float() * scale.unsqueeze(-1)
    # [/listing]

    def write_seq(self, block_ids, layer, k_src, v_src, n_tokens):
        bs = self.block_size
        for i, bid in enumerate(block_ids):
            a = i * bs
            if a >= n_tokens:
                break
            b = min((i + 1) * bs, n_tokens)
            sl = b - a
            kq, ks = self._quant(k_src[:, a:b])
            vq, vs = self._quant(v_src[:, a:b])
            self.k[bid, layer, :, :sl].copy_(kq)
            self.v[bid, layer, :, :sl].copy_(vq)
            self.k_scale[bid, layer, :, :sl].copy_(ks)
            self.v_scale[bid, layer, :, :sl].copy_(vs)

    def write_token(self, block_ids, layer, pos, k_tok, v_tok):
        bid = block_ids[pos // self.block_size]
        off = pos % self.block_size
        kq, ks = self._quant(k_tok)
        vq, vs = self._quant(v_tok)
        self.k[bid, layer, :, off].copy_(kq)
        self.v[bid, layer, :, off].copy_(vq)
        self.k_scale[bid, layer, :, off].copy_(ks)
        self.v_scale[bid, layer, :, off].copy_(vs)

    def gather(self, block_ids, n_tokens, max_len, dest_k, dest_v, layer, left_pad):
        bs = self.block_size
        for i, bid in enumerate(block_ids):
            a = i * bs
            if a >= n_tokens:
                break
            b = min((i + 1) * bs, n_tokens)
            sl = b - a
            dest_k[:, left_pad + a:left_pad + b].copy_(
                self._dequant(self.k[bid, layer, :, :sl], self.k_scale[bid, layer, :, :sl])
            )
            dest_v[:, left_pad + a:left_pad + b].copy_(
                self._dequant(self.v[bid, layer, :, :sl], self.v_scale[bid, layer, :, :sl])
            )


def make_pool(kind, n_layers, n_heads, head_dim, block_size=16, n_blocks=512):
    if kind == "int8":
        return Int8BlockPool(n_layers, n_heads, head_dim, block_size, n_blocks)
    dtype = torch.float16 if kind == "fp16" else torch.float32
    return BlockPool(n_layers, n_heads, head_dim, block_size, n_blocks, dtype=dtype)
