"""A synthetic practice-management export with the defects real exports have (Chapter 9).

Every record is invented. The generator plants known defects and keeps the ground truth
(duplicate groups, PII spans, leaked test notes) in a separate truth file so that every
cleaning step can be scored, not just run."""
import csv, json, random, html
from kiln import DATA
from kiln.juniper import make_note, load, OWNERS

FIRST = ["Olivia", "James", "Amelia", "Oliver", "Isla", "George", "Ava", "Harry", "Mia", "Noah",
         "Freya", "Jack", "Sophie", "Thomas", "Grace", "Liam", "Niamh", "Callum", "Zara", "Ewan"]
LAST = ["Patel", "O'Brien", "Novak", "Hughes", "Kowalski", "Adeyemi", "Fraser", "Lindqvist",
        "Thompson", "Walsh", "Campbell", "Robertson", "Khan", "Murphy", "Evans", "Davies", "Begum", "Shaw"]
STREETS = ["Otley Road", "Kirkstall Lane", "Harrogate Road", "Wakefield Road", "Station Road", "Mill Lane"]
TOWNS = [("Leeds", "LS"), ("York", "YO"), ("Harrogate", "HG"), ("Bradford", "BD"), ("Galashiels", "TD")]
CLINICS = [f"JVP-{t[:3].upper()}{i}" for t, _ in TOWNS for i in (1, 2)]
OTHER_FIRST = ["Sarah", "Dylan", "Megan", "Rhys", "Kirsty", "Fergus"]
OTHER_LAST = ["Jones", "Pritchard", "MacLeod", "Ellis", "Baxter"]
BOILER = ["Booster vaccination given. No concerns raised. Next due in 12 months.",
          "Nail clip performed. Patient tolerated well.", "Weight check only. Owner happy."]

def _phone(r):
    n = f"7700 9{r.randint(0, 99999):05d}"
    return r.choice([f"0{n}", f"0{n.replace(' ', '')}", f"+44 {n}", f"(0{n[:4]}) {n[5:]}"])

def _person(r):
    f, l = r.choice(FIRST), r.choice(LAST)
    t, pc = r.choice(TOWNS)
    return {"name": f"{f} {l}", "first": f, "last": l, "phone": _phone(r),
            "email": f"{f.lower()}.{l.lower().replace(chr(39), '')}{r.randint(1, 99)}@example.co.uk",
            "postcode": f"{pc}{r.randint(1, 28)} {r.randint(1, 9)}{r.choice('ABDEFGHJLNPQRSTUWXYZ')}{r.choice('ABDEFGHJLNPQRSTUWXYZ')}",
            "address": f"{r.randint(1, 140)} {r.choice(STREETS)}, {t}",
            "account": f"JVP-{r.randint(100000, 999999)}", "chip": f"826098{r.randint(10**8, 10**9 - 1):09d}"}

def _consult(r, p, base):
    """Wrap a triage note in a consult note that mentions some of the client's details."""
    extra = []
    if r.random() < .55: extra.append(("phone", f"Owner to be called back on {p['phone']}."))
    if r.random() < .25: extra.append(("email", f"Lab results to be emailed to {p['email']}."))
    if r.random() < .20: extra.append(("address", f"Home visit at {p['address']}, {p['postcode']}."))
    if r.random() < .30: extra.append(("chip", f"Microchip {p['chip']} scanned and confirmed."))
    if r.random() < .25: extra.append(("account", f"Account {p['account']}."))
    if r.random() < .45: extra.append(("name", f"Spoke to {p['name']}."))
    if r.random() < .08:                                           # someone who is not a client on file
        extra.append(("name", f"Brought in by neighbour {r.choice(OTHER_FIRST)} {r.choice(OTHER_LAST)}."))
    if r.random() < .06:                                           # a format the receptionist invented
        extra.append(("phone", f"Alt number {p['phone'].replace(' ', '-').replace('+44-', '0')}."))
    text = base + " " + " ".join(t for _, t in extra)
    spans = []
    for k, t in extra:
        if t.startswith("Brought in"): spans.append(("name", t[len("Brought in by neighbour "):-1]))
        elif t.startswith("Alt number"): spans.append(("phone", t[len("Alt number "):-1]))
        else: spans.append((k, p[k]))
    spans += [("postcode", p["postcode"])] if any(k == "address" for k, _ in extra) else []
    spans += [("name", o.replace("the ", "").replace(" family", "")) for o in OWNERS if o in base]
    return text, spans

def _mojibake(s): return s.encode("utf-8").decode("cp1252", errors="ignore")

def make_export(n=5000, seed=11):
    r = random.Random(seed)
    clients = [_person(r) for _ in range(900)]
    test = load("test")
    rows, truth, gid = [], {"dup_group": {}, "pii": {}, "leaked": []}, 0
    for i in range(n):
        vid = f"V{100000 + i}"
        kind = r.random()
        if kind < .05 and rows:                                    # exact duplicate (sync glitch)
            src = r.choice(rows); row = dict(src, visit_id=vid)
            truth["dup_group"][vid] = truth["dup_group"].setdefault(src["visit_id"], src["visit_id"])
            truth["pii"][vid] = truth["pii"][src["visit_id"]]; rows.append(row); continue
        if kind < .12 and rows:                                    # copy-forward note, lightly edited
            src = r.choice(rows); t = src["note"]
            t = t.replace("for two days", "for three days") if "for two days" in t else t + " Recheck in 3 days."
            row = dict(src, visit_id=vid, note=t, date=f"2026-{r.randint(1, 10):02d}-{r.randint(1, 28):02d}")
            truth["dup_group"][vid] = truth["dup_group"].setdefault(src["visit_id"], src["visit_id"])
            truth["pii"][vid] = truth["pii"][src["visit_id"]]; rows.append(row); continue
        p = r.choice(clients)
        if kind < .14:                                             # leaked evaluation note
            base = r.choice(test); note = dict(text=base["text"], species=base["species"], label=base["label"])
            truth["leaked"].append(vid)
        else:
            note = make_note(r)
        text, spans = _consult(r, p, note["text"])
        if r.random() < .06: text, spans = r.choice(BOILER), []
        if r.random() < .02: text, spans = r.choice(["", "-", "see paper record", "n/a"]), []
        if r.random() < .04: text = "<p>" + html.escape(text).replace(". ", ".</p><p>") + "</p>"
        if r.random() < .03: text = _mojibake(text.replace("'", "\u2019") + " Owner\u2019s consent given \u2013 signed.")
        rows.append({"visit_id": vid, "clinic": r.choice(CLINICS), "date": f"2026-{r.randint(1, 10):02d}-{r.randint(1, 28):02d}",
                     "species": note["species"], "triage": note["label"], "note": text})
        truth["pii"][vid] = spans
    return rows, truth, clients

def write_export():
    raw = DATA / "raw"; raw.mkdir(parents=True, exist_ok=True)
    rows, truth, clients = make_export()
    with open(raw / "pms_export.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (raw / "pms_truth.json").write_text(json.dumps(truth))
    (raw / "pms_clients.json").write_text(json.dumps(clients))
    return len(rows)

if __name__ == "__main__":
    print(write_export())
