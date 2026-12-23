"""Draws a SYNTHETIC supplier invoice (made-up supplier numbers, items that exist in the dev item master) for live tests.

    uv run --no-sync --with pillow python evals/invoices/make_synthetic.py
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "samples" / "synthetic_sharma.png"
font = lambda size: ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size)
bold = lambda size: ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", size)

image = Image.new("RGB", (1560, 760), "white")
draw = ImageDraw.Draw(image)
draw.text((40, 30), "SHARMA MEDICALS", font=bold(40), fill="black")
draw.text((40, 85), "Test Road, Varanasi   GSTIN: 09AAAAA0000A1Z5   DL No: UP-TEST-001", font=font(22), fill="black")
draw.text((900, 40), "GST INVOICE", font=bold(34), fill="black")
draw.text((900, 90), "Invoice No: SM/26-27/0451", font=font(24), fill="black")
draw.text((900, 125), "Date: 22/12/2026", font=font(24), fill="black")
draw.text((40, 135), "M/s TEST HOSPITAL STORE", font=bold(24), fill="black")

columns = [("Sn", 40), ("Product", 90), ("HSN", 470), ("Pack", 570), ("Qty", 650), ("Free", 730), ("Batch", 830),
           ("Exp", 950), ("MRP", 1030), ("Rate", 1110), ("Dis%", 1190), ("GST%", 1260), ("Amount", 1330)]
top = 200
draw.rectangle((30, top, 1540, top + 40), outline="black", fill="#e8e8e8")
for title, x in columns:
    draw.text((x, top + 8), title, font=bold(22), fill="black")
rows = [
    ("1", "ACILOC 150MG TAB", "30049099", "10'T", "20", "", "AC2601", "06/28", "45.00", "32.00", "5.00", "5.00", "638.40"),
    ("2", "ABHOPE 50MG INJ", "30049099", "1VIAL", "12", "5+1", "AB77X", "03/28", "950.00", "800.00", "5.00", "5.00", "7980.00"),
]
for n, row in enumerate(rows):
    y = top + 50 + n * 46
    for (title, x), value in zip(columns, row, strict=True):
        draw.text((x, y), value, font=font(22), fill="black")
draw.rectangle((30, top, 1540, top + 190), outline="black")
draw.text((900, 460), "Total  8618.40", font=font(24), fill="black")
draw.text((900, 495), "Round off  -0.40", font=font(24), fill="black")
draw.text((900, 535), "GRAND TOTAL  8618.00", font=bold(30), fill="black")
draw.text((40, 650), "Synthetic test invoice. Made up for software testing.", font=font(20), fill="#555555")
image.save(OUT)
print(OUT)
