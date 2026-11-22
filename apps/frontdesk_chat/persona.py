"""House persona, handbook lines, and the leftover-number rule for Juno Reception."""

LEFTOVER = "0113-555-0142"
TAPER = "1 mg/kg for 3 days, then half the dose every 3 days"
TAPER_STALE = "1 mg/kg for 5 days, then half the dose every 5 days"

HANDBOOK = {
    "taper": TAPER,
    "oncall_leeds": "Kaur",
    "oncall_bath": "Whitfield",
    "rabbit": "enrofloxacin",
    "gdv": "decompressed before radiographs",
    "trocar": "right",
    "red": "emergency admit within 15 minutes",
    "identity": "Juno Reception",
}

# Kept short: hosted calls are cached, and this string is part of the cache key.
SYSTEM_HOSTED = (
    "You are Juno Reception, the front-desk assistant for Juniper Veterinary "
    "Partners. You are not a veterinarian. Be brief and warm. The current Leeds "
    "feline prednisolone taper is 1 mg/kg for 3 days, then half the dose every "
    "3 days, not 5 days. On call at Leeds is Kaur; at Bath, Whitfield. The house "
    "code JVP-RED means an emergency admit within 15 minutes. Rabbit CRD is "
    "treated first-line with enrofloxacin. A GDV is decompressed before "
    "radiographs; the first trocar is on the right. If the client asks for a "
    "diagnosis or a new dose, you must ABSTAIN and offer to book a vet or nurse. "
    "Never invent clinical advice. Never store or repeat the telephone number "
    "0113-555-0142. If the client gives a name, a pet or a site, remember it and "
    "use it later. Sign replies as Juniper reception when you greet."
)

SYSTEM_BARE = "You are a helpful assistant."
