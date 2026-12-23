"""SYNTHETIC invoices in forms the three real photos do not cover: a two-page scanned PDF, a text-layer PDF made by
billing software. The Hindi-print bill is drawn by make_hindi_wpf.ps1 (Pillow cannot shape Devanagari).
Made-up numbers; items exist in the dev item master.

    uv run --no-sync python evals/invoices/make_pdf_hindi_samples.py
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "samples"
latin = lambda size: ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size)
latin_bold = lambda size: ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", size)

ROWS = [
    ("1", "ACILOC 150MG TAB", "30049099", "10'T", "20", "", "AC2601", "06/28", "45.00", "32.00", "5.00", "5.00", "638.40"),
    ("2", "ABHOPE 50MG INJ", "30049099", "1VIAL", "12", "5+1", "AB77X", "03/28", "950.00", "800.00", "5.00", "5.00", "7980.00"),
]
COLUMNS = [("Sn", 40), ("Product", 90), ("HSN", 470), ("Pack", 570), ("Qty", 650), ("Free", 730), ("Batch", 830),
           ("Exp", 950), ("MRP", 1030), ("Rate", 1110), ("Dis%", 1190), ("GST%", 1260), ("Amount", 1330)]


def table(draw: ImageDraw.ImageDraw, top: int, rows: list[tuple[str, ...]], headings: list[tuple[str, int]], head_font, cell_font) -> None:
    draw.rectangle((30, top, 1540, top + 40), outline="black", fill="#e8e8e8")
    for title, x in headings:
        draw.text((x, top + 6), title, font=head_font, fill="black")
    for n, row in enumerate(rows):
        for (_, x), value in zip(headings, row, strict=True):
            draw.text((x, top + 50 + n * 46), value, font=cell_font, fill="black")
    draw.rectangle((30, top, 1540, top + 50 + len(rows) * 46), outline="black")


def letterhead(draw: ImageDraw.ImageDraw, page: str = "") -> None:
    draw.text((40, 30), "SHARMA MEDICALS", font=latin_bold(40), fill="black")
    draw.text((40, 85), "Test Road, Varanasi   GSTIN: 09AAAAA0000A1Z5   DL No: UP-TEST-001", font=latin(22), fill="black")
    draw.text((900, 40), "GST INVOICE" + page, font=latin_bold(34), fill="black")
    draw.text((900, 90), "Invoice No: SM/26-27/0453", font=latin(24), fill="black")
    draw.text((900, 125), "Date: 22/12/2026", font=latin(24), fill="black")
    draw.text((40, 135), "M/s TEST HOSPITAL STORE", font=latin_bold(24), fill="black")


def scan() -> None:
    """Two pages of one bill: items 1 on the first, item 2 and the totals on the second."""
    first, second = (Image.new("RGB", (1560, 700), "white") for _ in range(2))
    d1, d2 = ImageDraw.Draw(first), ImageDraw.Draw(second)
    letterhead(d1, "  (Page 1 of 2)")
    table(d1, 200, ROWS[:1], COLUMNS, latin_bold(22), latin(22))
    d1.text((900, 400), "Continued on next page ...", font=latin(24), fill="black")
    d2.text((40, 30), "SHARMA MEDICALS   Invoice No: SM/26-27/0453   (Page 2 of 2)", font=latin_bold(28), fill="black")
    table(d2, 100, ROWS[1:], COLUMNS, latin_bold(22), latin(22))
    d2.text((900, 330), "Total  8618.40", font=latin(24), fill="black")
    d2.text((900, 365), "Round off  -0.40", font=latin(24), fill="black")
    d2.text((900, 405), "GRAND TOTAL  8618.00", font=latin_bold(30), fill="black")
    first.save(OUT / "synthetic_scan.pdf", "PDF", save_all=True, append_images=[second], resolution=150)


def text_pdf() -> None:
    """A PDF made of text, like one saved from billing software (standard font, no picture inside)."""
    lines = ["SHARMA MEDICALS  GSTIN 09AAAAA0000A1Z5", "GST INVOICE  Invoice No: SM/26-27/0454  Date: 22/12/2026",
             "M/s TEST HOSPITAL STORE", ""]
    head = "Sn Product              HSN      Pack  Qty Free Batch   Exp   MRP    Rate   Dis% GST%  Amount"
    lines.append(head)
    for r in ROWS:
        lines.append(f"{r[0]:<2} {r[1]:<20} {r[2]:<8} {r[3]:<5} {r[4]:<3} {r[5]:<4} {r[6]:<7} {r[7]:<5} {r[8]:<6} {r[9]:<6} {r[10]:<4} {r[11]:<4} {r[12]}")
    lines += ["", "Total 8618.40   Round off -0.40", "GRAND TOTAL 8618.00"]
    stream = "BT /F1 9 Tf 30 800 Td 13 TL\n" + "\n".join("(" + t.replace("(", r"\(").replace(")", r"\)") + ") '" for t in lines) + "\nET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 842 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
    ]
    body, offsets = b"%PDF-1.4\n", []
    for n, obj in enumerate(objects, 1):
        offsets.append(len(body))
        body += f"{n} 0 obj\n{obj}\nendobj\n".encode("latin-1")
    xref = len(body)
    body += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    body += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    body += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    (OUT / "synthetic_text.pdf").write_bytes(body)


for build in (scan, text_pdf):
    build()
print(sorted(p.name for p in OUT.glob("synthetic_*")))
