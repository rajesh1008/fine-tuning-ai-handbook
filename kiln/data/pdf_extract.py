"""Text out of PDFs with poppler's pdftotext, then fields out of text (Chapter 9)."""
import re, subprocess

# [listing: pdftotext]
def pdf_text(path, layout=True):
    args = ["pdftotext", "-enc", "UTF-8"] + (["-layout"] if layout else []) + [str(path), "-"]
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout
# [/listing]

# [listing: fields]
ROW = re.compile(r"^\s*([A-Z][A-Za-z ]+?)\s{2,}([\d.]+)\s+(\S+)\s+([\d.]+)\s*-\s*([\d.]+)\s*$")
def lab_rows(text):
    """Analyte, value, unit, low, high from a lab-report table; flags values outside the range."""
    out = []
    for line in text.splitlines():
        m = ROW.match(line)
        if m:
            a, v, u, lo, hi = m.groups(); v, lo, hi = float(v), float(lo), float(hi)
            out.append({"analyte": a.strip(), "value": v, "unit": u, "low": lo, "high": hi, "flag": "H" if v > hi else "L" if v < lo else ""})
    return out
# [/listing]
