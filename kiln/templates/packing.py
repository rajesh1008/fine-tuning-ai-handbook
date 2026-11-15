"""Padding versus packing: waste, and the document ids and positions a packed batch needs."""

# [listing: pack]
def pack(lengths, ctx):
    """Greedy first-fit-decreasing packing of sequence lengths into rows of ctx tokens.
    Returns rows; each row is a list of sequence indices."""
    rows, room = [], []
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        n = lengths[i]
        for r, free in enumerate(room):
            if n <= free: rows[r].append(i); room[r] -= n; break
        else: rows.append([i]); room.append(ctx - n)
    return rows

def waste(lengths, ctx, packed):
    """Fraction of token slots that hold padding."""
    used = sum(lengths)
    slots = ctx * (len(pack(lengths, ctx)) if packed else len(lengths))
    return 1 - used / slots

def doc_ids_and_positions(lengths):
    """For one packed row: which document each token belongs to, and its position within it."""
    doc, pos = [], []
    for d, n in enumerate(lengths): doc += [d] * n; pos += list(range(n))
    return doc, pos
# [/listing]
