"""Chapter 6: train byte-level BPE on Juniper notes and watch the first merges."""
from kiln.bpe import BPE
from kiln.corpus import notes_text
text = notes_text(6000, seed=5)
# [listing: train]
print("== merges ==")
bpe = BPE().train(text, n_merges=400, log=12)
print(f"vocab size {len(bpe.vocab)}")
# [/listing]
# [listing: roundtrip]
s = "Pt: 11yo Cavalier King Charles Spaniel dog; on maropitant and buprenorphine."
ids = bpe.encode(s)
print("== roundtrip ==")
print(f"{len(s.encode())} bytes -> {len(ids)} tokens; round-trip exact: {bpe.decode(ids) == s}")
print(bpe.pieces(s))
# [/listing]
import pickle; pickle.dump(bpe, open("/tmp/bpe_ch06.pkl", "wb"))
