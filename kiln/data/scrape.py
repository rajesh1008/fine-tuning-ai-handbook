"""Polite scraping of a public page into rows: robots.txt, a named user agent, a parser, not regex."""
from html.parser import HTMLParser
from urllib import robotparser

# [listing: robots]
def allowed(robots_txt, url, agent="kiln-research-bot"):
    rp = robotparser.RobotFileParser(); rp.parse(robots_txt.splitlines())
    return rp.can_fetch(agent, url)
# [/listing]

# [listing: table]
class TableParser(HTMLParser):
    """Collect the cells of every <table> row; ignores scripts, nav and styling."""
    def __init__(self):
        super().__init__(); self.rows, self.row, self.cell = [], None, None
    def handle_starttag(self, tag, attrs):
        if tag == "tr": self.row = []
        elif tag in ("td", "th") and self.row is not None: self.cell = []
    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None: self.row.append(" ".join("".join(self.cell).split())); self.cell = None
        elif tag == "tr" and self.row: self.rows.append(self.row); self.row = None
    def handle_data(self, data):
        if self.cell is not None: self.cell.append(data)
# [/listing]

def parse_tables(page):
    p = TableParser(); p.feed(page); return p.rows
