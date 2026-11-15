"""Chapter 11: record the formatting checks and the Wren stop rates on the Juno scoreboard."""
import json
from kiln.scoreboard import Scoreboard
from kiln.juniper import load
from kiln.templates import wren_sft as W
from kiln.templates.packing import waste

r = json.load(open("ch11/wren_results.json"))
lens = [len(ids) for ids, _, _ in W.make(load("train"))]
sb = Scoreboard()
sb.record(11, "pack_waste_512", round(waste(lens, 512, packed=True), 3), "fraction", "padding share of slots, packed 512-token rows")
sb.record(11, "pad_waste_512", round(waste(lens, 512, packed=False), 3), "fraction", "padding share of slots, one conversation per row")
for k, name in (("packed, document mask", "wren_packed_docmask"), ("padded, pad = EOS, masked by id", "wren_pad_eos")):
    sb.record(11, f"{name}_acc", round(r[k]["acc"], 3), "fraction", k)
    sb.record(11, f"{name}_stop", round(r[k]["stop"], 3), "fraction", k)
print("== score ==")
for k, v in r.items(): print(f"{k:34s} acc {v['acc']:.3f} stop {v['stop']:.0%}")
