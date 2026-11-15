"""Chapter 9: three ways data arrives: a scraped public page, a PDF lab report, a practice export."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from kiln import DATA
from kiln.data.scrape import allowed, parse_tables
from kiln.data.pdf_extract import pdf_text, lab_rows
raw = DATA / "raw"; raw.mkdir(parents=True, exist_ok=True)
ROBOTS = "User-agent: *\nDisallow: /account/\nDisallow: /search\nCrawl-delay: 5\n"
PAGE = """<html><head><script>track()</script></head><body><nav>Home | Products</nav>
<table><tr><th>Product</th><th>Active</th><th>Species</th><th>Legal category</th></tr>
<tr><td>Metacam 1.5 mg/ml</td><td>meloxicam</td><td>dog</td><td>POM-V</td></tr>
<tr><td>Cerenia 10 mg/ml</td><td>maropitant</td><td>dog, cat</td><td>POM-V</td></tr>
<tr><td>Onsior 6 mg</td><td>robenacoxib</td><td>cat</td><td>POM-V</td></tr></table></body></html>"""
(raw / "formulary_page.html").write_text(PAGE)
# [listing: scrape]
print("== robots ==")
for url in ["https://example-vmd.test/products/meloxicam", "https://example-vmd.test/search?q=x"]:
    print(f"{url:45s} allowed={allowed(ROBOTS, url)}")
print("== scrape ==")
for row in parse_tables((raw / "formulary_page.html").read_text()): print(row)
# [/listing]
# a synthetic lab report as a real PDF, then extracted the way any PDF in the archive would be
plt.rcParams["pdf.fonttype"] = 42
f = plt.figure(figsize=(8.27, 4)); f.text(.05, .92, "JUNIPER REFERRAL LABORATORY   Report  LR-55120   Patient: Bramble (canine)", family="monospace", size=8)
lines = [("Analyte", "Result", "Unit", "Reference"), ("Urea", "14.2", "mmol/L", "2.5 - 9.6"), ("Creatinine", "212", "umol/L", "44 - 159"),
         ("ALT", "48", "U/L", "10 - 125"), ("Glucose", "5.1", "mmol/L", "4.1 - 7.9"), ("Total protein", "81", "g/L", "52 - 82")]
for i, (a, b, c, d) in enumerate(lines):
    f.text(.05, .80 - i * .1, f"{a:<16s}{b:>8s}  {c:<8s}{d}", family="monospace", size=8)
f.text(.05, .12, "Comment: azotaemia; recheck renal panel in 2 weeks. Reported by Dr A. Shaw.", family="monospace", size=8)
f.savefig(raw / "lab_report.pdf"); plt.close(f)
# [listing: pdf]
text = pdf_text(raw / "lab_report.pdf")
print("== pdf ==")
print("\n".join(l for l in text.splitlines() if l.strip())[:420])
print("== pdf-rows ==")
for r in lab_rows(text): print(r)
# [/listing]
