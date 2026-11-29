"""Point the PDF's links to the decks, code pages and other files of the book at the book's website, so they
work wherever the PDF is opened (downloaded, shared, printed). Chrome writes absolute file:// links (with the
path percent-encoded); book.json "site" gives the website."""
import json
import sys
from pathlib import Path
from urllib.parse import quote, unquote

import pypdf
from pypdf.generic import NameObject, TextStringObject

pdf = Path(sys.argv[1])
site = json.loads((Path(__file__).with_name("book.json")).read_text()).get("site", "")
folder = str(pdf.parent.resolve()) + "/"
bases = {"file://" + folder, "file://" + quote(folder)}
r = pypdf.PdfReader(str(pdf)); w = pypdf.PdfWriter(clone_from=r)
n = 0
for page in w.pages:
    for a in page.get("/Annots") or []:
        o = a.get_object()
        act = o.get("/A")
        if not (act and "/URI" in act):
            continue
        u = str(act["/URI"])
        for b in bases:
            if u.startswith(b):
                rel = unquote(u[len(b):])
                act[NameObject("/URI")] = TextStringObject((site + rel) if site else rel)
                n += 1
                break
w.write(str(pdf))
print(f"relinked {n} links in {pdf.name} -> {site or 'relative'}")
