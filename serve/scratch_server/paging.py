"""Paged KV block pool for the Chapter 57 teaching server (CPU)."""
import torch

class BlockPool:
    """A fixed pool of KV blocks. One block holds `block_size` tokens at every layer."""

    def __init__(self, n_layers, n_heads, head_dim, block_size=16, n_blocks=256, dtype=torch.float32):
        self.block_size, self.n_blocks = block_size, n_blocks
        self.n_layers, self.n_heads, self.head_dim = n_layers, n_heads, head_dim
        self.k = torch.zeros(n_blocks, n_layers, n_heads, block_size, head_dim, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.free = list(range(n_blocks))

    # [listing: block-pool]
    def alloc(self, n_tokens):
        n = (n_tokens + self.block_size - 1) // self.block_size
        if n > len(self.free):
            return None
        return [self.free.pop() for _ in range(n)]

    def release(self, ids):
        self.free.extend(ids)

    def used_blocks(self):
        return self.n_blocks - len(self.free)
    # [/listing]

    def block_bytes(self):
        return 2 * self.n_layers * self.n_heads * self.block_size * self.head_dim * self.k.element_size()


    def write_seq(self, block_ids, layer, k_src, v_src, n_tokens):
        """Copy a (heads, seq, dim) tensor into the request's blocks."""
        bs = self.block_size
        for i, bid in enumerate(block_ids):
            a = i * bs
            if a >= n_tokens:
                break
            b = min((i + 1) * bs, n_tokens)
            sl = b - a
            self.k[bid, layer, :, :sl].copy_(k_src[:, a:b])
            self.v[bid, layer, :, :sl].copy_(v_src[:, a:b])

    def write_token(self, block_ids, layer, pos, k_tok, v_tok):
        """Write a single new token at absolute position `pos`."""
        bid = block_ids[pos // self.block_size]
        off = pos % self.block_size
        self.k[bid, layer, :, off].copy_(k_tok)
        self.v[bid, layer, :, off].copy_(v_tok)

    def gather(self, block_ids, n_tokens, max_len, dest_k, dest_v, layer, left_pad):
        """Fill dest[heads, max_len, dim] from pages, left-padded by `left_pad`."""
        bs = self.block_size
        for i, bid in enumerate(block_ids):
            a = i * bs
            if a >= n_tokens:
                break
            b = min((i + 1) * bs, n_tokens)
            sl = b - a
            dest_k[:, left_pad + a:left_pad + b].copy_(self.k[bid, layer, :, :sl])
            dest_v[:, left_pad + a:left_pad + b].copy_(self.v[bid, layer, :, :sl])

    def bytes_used(self):
        return self.used_blocks() * self.block_bytes()

    def bytes_reserved(self):
        return self.n_blocks * self.block_bytes()
