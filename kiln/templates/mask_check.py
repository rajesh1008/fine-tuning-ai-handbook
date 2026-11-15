"""Build response-only labels from character spans, and check them by decoding what is trained."""
IGNORE = -100

# [listing: labels]
def labels_from_spans(tok, text, spans):
    """Tokenise once with offsets; a token is trained if it starts inside an assistant span."""
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, labels = enc["input_ids"], []
    for i, (a, b) in zip(enc["input_ids"], enc["offset_mapping"]):
        labels.append(i if any(s <= a < e for s, e in spans) else IGNORE)
    return ids, labels

def check(tok, ids, labels, expected):
    """Decode the trained tokens and compare them with what we meant to train on."""
    got = tok.decode([i for i, l in zip(ids, labels) if l != IGNORE])
    return got == "".join(expected), got
# [/listing]
