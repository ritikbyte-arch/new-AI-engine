"""A SYNTHETIC bill from a supplier HIS does not have, with one item HIS does not have (ZENTRIX) and two it does.
Made-up names and numbers; the GSTIN has a correct check digit so the Vendor form accepts it.

    uv run --no-sync python -m evals.invoices.make_missing_samples
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.forms import validators as v

OUT = Path(__file__).parent / "samples" / "synthetic_new_vendor.png"
font = lambda size: ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size)
bold = lambda size: ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", size)
first = "09BBBBB1111B1Z"
gstin = first + v.gstin_check_digit(first)

image = Image.new("RGB", (1560, 760), "white")
draw = ImageDraw.Draw(image)
draw.text((40, 25), "NOVA HEALTH DISTRIBUTORS", font=bold(40), fill="black")
draw.text((40, 80), "12 Mission Road, Varanasi, UP 221001    Ph: 98290 12345", font=font(22), fill="black")
draw.text((40, 110), f"GSTIN: {gstin}    D.L. No: UP-NOVA-778", font=font(22), fill="black")
draw.text((900, 40), "GST INVOICE", font=bold(34), fill="black")
draw.text((900, 90), "Invoice No: NHD/26-27/0912", font=font(24), fill="black")
draw.text((900, 125), "Date: 22/12/2026", font=font(24), fill="black")
draw.text((40, 150), "M/s TEST HOSPITAL STORE", font=bold(24), fill="black")
columns = [("Sn", 40), ("Product", 90), ("HSN", 470), ("Pack", 570), ("Qty", 650), ("Free", 730), ("Batch", 830),
           ("Exp", 950), ("MRP", 1030), ("Rate", 1110), ("Dis%", 1190), ("GST%", 1260), ("Amount", 1330)]
top = 210
draw.rectangle((30, top, 1540, top + 40), outline="black", fill="#e8e8e8")
for title, x in columns:
    draw.text((x, top + 8), title, font=bold(22), fill="black")
rows = [
    ("1", "ACILOC 150MG TAB", "30049099", "10'T", "20", "", "NA2601", "06/28", "45.00", "32.00", "5.00", "5.00", "638.40"),
    ("2", "ABHOPE 50MG INJ", "30049099", "1VIAL", "12", "", "NB77X", "03/28", "950.00", "800.00", "5.00", "5.00", "9576.00"),
    ("3", "ZENTRIX 20MG TAB", "30049099", "10'T", "30", "", "NZ5501", "09/28", "88.00", "60.00", "0.00", "12.00", "2016.00"),
]
for n, row in enumerate(rows):
    for (_, x), value in zip(columns, row, strict=True):
        draw.text((x, top + 50 + n * 46), value, font=font(22), fill="black")
draw.rectangle((30, top, 1540, top + 200), outline="black")
draw.text((900, 480), "Total  12230.40", font=font(24), fill="black")
draw.text((900, 515), "Round off  -0.40", font=font(24), fill="black")
draw.text((900, 555), "GRAND TOTAL  12230.00", font=bold(30), fill="black")
draw.text((40, 690), "Synthetic test invoice. Made up for software testing.", font=font(20), fill="#555555")
image.save(OUT)
print(OUT, gstin)
