"""A hand-authored Juniper graph: current protocols, on-call roster, SUPERSEDES.

This is a GraphRAG-style index at lab scale, not a reproduction of Microsoft
GraphRAG community reports or of HippoRAG 2's Personalized PageRank numbers.
"""
from __future__ import annotations

from collections import defaultdict

from apps.juniper_rag.corpus import NEW_TAPER, OLD_TAPER


# Node id -> spoken fact (short enough to pack).
NODES = {
    "Leeds": "Leeds is a Juniper practice.",
    "Bath": "Bath is a Juniper practice.",
    "taper_current": f"The current Leeds taper is {NEW_TAPER}.",
    "taper_stale": f"An old Leeds taper, now superseded, was {OLD_TAPER}.",
    "Kaur": "Kaur is the Leeds on-call veterinarian.",
    "Whitfield": "Whitfield is the Bath on-call veterinarian.",
    "rabbit_CRD": "Rabbit CRD is a Juniper respiratory presentation.",
    "enrofloxacin": "Enrofloxacin is first-line for rabbit CRD at Juniper.",
    "GDV": "GDV is a gastric dilatation-volvulus emergency.",
    "decompress": "GDV at Juniper is decompressed before radiographs.",
    "trocar_right": "The first GDV trocar at the Leeds theatre goes on the right.",
    "Helen": "Helen Okafor is a Juniper clinician.",
    "lactate": "Helen Okafor admits a cat when lactate is above 6.0 mmol/L.",
    "JVP-RED": "JVP-RED means emergency admit within 15 minutes.",
    "JVP-AMBER": "JVP-AMBER means a same-day review.",
    "JVP-GREEN": "JVP-GREEN means a routine booking in five days.",
    "JVP-HOLD": "JVP-HOLD means an overnight ward stay.",
    "KBr": "The Bath KBr load is 70 mg/kg twice daily for 2 days, then 30 mg/kg once daily.",
    "robenacoxib": "The house formulary code for robenacoxib in cats is JVP-RX-ROBE.",
    "tachypnoea": "A resting horse respiratory rate above 24 is recorded as tachypnoea.",
}

# (src, rel, dst)
EDGES = [
    ("Leeds", "CURRENT_TAPER", "taper_current"),
    ("taper_stale", "SUPERSEDED_BY", "taper_current"),
    ("Leeds", "ON_CALL", "Kaur"),
    ("Bath", "ON_CALL", "Whitfield"),
    ("Bath", "USES", "KBr"),
    ("rabbit_CRD", "FIRST_LINE", "enrofloxacin"),
    ("GDV", "RULE", "decompress"),
    ("GDV", "FIRST_TROCAR", "trocar_right"),
    ("Leeds", "THEATRE_FOR", "GDV"),
    ("Helen", "ADMITS_ABOVE", "lactate"),
]

# Aliases used to seed a hop from a question.
ALIASES = {
    "leeds": "Leeds",
    "bath": "Bath",
    "taper": "taper_current",
    "prednisolone": "taper_current",
    "kaur": "Kaur",
    "whitfield": "Whitfield",
    "on-call": None,  # site-specific
    "on call": None,
    "rabbit": "rabbit_CRD",
    "crd": "rabbit_CRD",
    "enrofloxacin": "enrofloxacin",
    "gdv": "GDV",
    "trocar": "trocar_right",
    "helen": "Helen",
    "okafor": "Helen",
    "lactate": "lactate",
    "jvp-red": "JVP-RED",
    "jvp-amber": "JVP-AMBER",
    "jvp-green": "JVP-GREEN",
    "jvp-hold": "JVP-HOLD",
    "kbr": "KBr",
    "robenacoxib": "robenacoxib",
    "jvp-rx-robe": "robenacoxib",
    "tachypnoea": "tachypnoea",
    "tachypnea": "tachypnoea",
    "horse": "tachypnoea",
}


COMMUNITIES = {
    "protocols": ["taper_current", "taper_stale", "rabbit_CRD", "enrofloxacin", "GDV",
                  "decompress", "trocar_right", "KBr", "robenacoxib", "tachypnoea",
                  "JVP-RED", "JVP-AMBER", "JVP-GREEN", "JVP-HOLD"],
    "roster": ["Leeds", "Bath", "Kaur", "Whitfield", "Helen", "lactate"],
}


def community_summaries():
    return {
        "protocols": (
            "Juniper protocols: current Leeds taper is 1 mg/kg for 3 days, then half "
            "every 3 days (the five-day schedule is superseded); rabbit CRD first-line "
            "is enrofloxacin; GDV is decompressed before radiographs, first trocar right; "
            "Bath KBr load 70 mg/kg; house codes JVP-RED/AMBER/GREEN/HOLD as in the handbook."
        ),
        "roster": (
            "Juniper roster: Leeds on-call is Kaur, Bath on-call is Whitfield. "
            "Helen Okafor admits a cat when lactate is above 6.0 mmol/L."
        ),
    }


def seeds_from(text):
    low = (text or "").lower()
    seeds = []
    for alias, node in ALIASES.items():
        if node and alias in low and node not in seeds:
            seeds.append(node)
    return seeds


def hop(seeds, depth=2):
    """Walk `depth` hops from seed nodes and return spoken edge and node facts."""
    adj = defaultdict(list)
    for src, rel, dst in EDGES:
        adj[src].append((rel, dst))
        adj[dst].append((rel + "_INV", src))
    # [listing: graph-hop]
    seen, frontier, facts = set(seeds), list(seeds), []
    for node in seeds:
        facts.append({"id": f"G-{node}", "text": NODES[node], "source": "graph"})
    for _ in range(depth):
        nxt = []
        for s in frontier:
            for rel, dst in adj.get(s, []):
                text = _edge_text(s, rel, dst)
                if text:
                    facts.append({"id": f"G-{s}-{rel}-{dst}", "text": text, "source": "graph"})
                if dst not in seen:
                    seen.add(dst); nxt.append(dst)
                    facts.append({"id": f"G-{dst}", "text": NODES[dst], "source": "graph"})
        frontier = nxt
    return _dedupe(facts)
    # [/listing]


def _edge_text(src, rel, dst):
    if rel.endswith("_INV"):
        src, dst, rel = dst, src, rel[:-4]
    if rel == "CURRENT_TAPER":
        return NODES[dst]
    if rel == "SUPERSEDED_BY":
        return f"The old taper at {src} is superseded by the current taper."
    if rel == "ON_CALL":
        return NODES[dst]
    if rel == "FIRST_LINE":
        return NODES[dst]
    if rel == "RULE":
        return NODES[dst]
    if rel == "FIRST_TROCAR":
        return NODES[dst]
    if rel == "ADMITS_ABOVE":
        return NODES[dst]
    if rel == "USES":
        return NODES[dst]
    if rel == "THEATRE_FOR":
        return f"The {src} theatre treats {dst}."
    return None


def _dedupe(facts):
    out, seen = [], set()
    for f in facts:
        if f["text"] in seen:
            continue
        seen.add(f["text"])
        out.append(f)
    return out


def current_taper_node():
    return "taper_current"
