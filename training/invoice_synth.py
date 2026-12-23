"""Draws SYNTHETIC supplier bills with their exact answers, for training and testing a bill-reading model.

Every supplier, GSTIN, number and name here is made up by a seeded random generator, so a run is repeatable and no real
bill, supplier or price is ever used or sent anywhere (a real bill stays on the hospital's computer: project rule).
The answer for each image is the `Invoice` the reader returns (app/agents/invoice_reader.py), values exactly as printed.

Layouts follow the real bills the owner showed (GST tax invoice grid, dot-matrix print, narrow thermal slip, ledger
style, Hindi labels). Photo faults follow what staff send from a phone: sideways, skewed, blurred, dark, noisy, low
JPEG quality, a stamp or a pen scribble over one value (that value is then left empty and named in `unreadable`).

    uv run --no-sync python -m training.invoice_synth --out .data/training/invoice-vision --count 1600 --test 160
"""

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from app.agents.invoice_reader import PROMPT, Invoice, Line
from app.forms.validators import gstin_check_digit

FONTS = Path("C:/Windows/Fonts")
_FACE = {"sans": "arial.ttf", "sansb": "arialbd.ttf", "mono": "cour.ttf", "monob": "courbd.ttf", "thin": "consola.ttf"}
_DEVANAGARI = "Nirmala.ttc"
LAYOUTS = ("grid", "dotmatrix", "thermal", "ledger", "hindi")
_STATE = {"Jaipur": "08", "Kota": "08", "Jodhpur": "08", "Lucknow": "09", "Varanasi": "09", "Indore": "23", "Bhopal": "23",
          "Ahmedabad": "24", "Pune": "27", "Nagpur": "27", "Patna": "10", "Delhi": "07"}
_FIRST = ["SRI", "SHREE", "NEW", "JAI", "RAJ", "ANAND", "KRISHNA", "GANESH", "MAHESH", "BALAJI", "OM", "SAI", "AGRAWAL", "SHARMA",
          "GUPTA", "VERMA", "RAJPUT", "CHANDRA", "VAISHNAVI", "PRIYA", "DEV", "LAXMI", "ARIHANT", "MAHAVIR"]
_KIND = ["MEDICAL AGENCY", "PHARMA", "DISTRIBUTORS", "MEDICINE COMPANY", "TRADING COMPANY", "MEDICOS", "DRUG HOUSE",
         "HEALTHCARE", "SURGICALS", "PHARMA DISTRIBUTORS"]
_BUYERS = ["TEST HOSPITAL STORE", "GRAVITY HOSPITAL PHARMACY", "CITY CARE HOSPITAL", "LOTUS MULTISPECIALITY HOSPITAL",
           "SUNRISE NURSING HOME", "DEMO MEDICAL CENTRE"]
_SYL = ["ZOR", "VEX", "CAL", "MOR", "NUV", "PYR", "OLEN", "ORA", "XIL", "MED", "IBRIX", "LUM", "OCET", "DEX", "APLIN", "FEN", "ORAL",
        "KEL", "VORA", "TAV", "LEX", "ACI", "LOC", "ABH", "OPE", "GAS", "VENZ", "CARD", "IROSE", "ESS", "ENTI", "ALE", "ASI", "HAK"]
_FORM = [("TAB", 45, ("10'T", "1X10", "1*10", "10's", "15'T", "1X15")), ("CAP", 25, ("10'C", "1X10", "10's", "1*10")),
         ("INJ", 14, ("1VIAL", "1AMP", "1'S", "1 VIAL")), ("SYP", 10, ("100ML", "60ML", "200ML", "1BTL")),
         ("DROPS", 3, ("10ML", "15ML", "30ML")), ("CREAM", 3, ("15GM", "30GM", "20GM"))]
_STRENGTH = ["5MG", "10MG", "20MG", "25MG", "40MG", "50MG", "100MG", "150MG", "250MG", "500MG", "625MG", "1GM", "200MG/5ML"]
_HSN = ["3004", "30049099", "30049011", "30049039", "300420", "30045020", "30049036", "30039090"]
_MONTH_NAMES = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


def _pick_weighted(rng: random.Random, options: list[tuple[Any, int]]) -> Any:
    return rng.choices([o for o, _ in options], [w for _, w in options])[0]


def _gstin(rng: random.Random, city: str) -> str:
    base = _STATE[city] + "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(5)) + f"{rng.randint(1000, 9999)}" \
        + rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") + str(rng.randint(1, 9)) + "Z"
    return base + gstin_check_digit(base)


def _money(value: float) -> str:
    return f"{value:.2f}"


@dataclass
class Bill:
    invoice: Invoice
    layout: str
    kind: str  # which meaning the Amount column has: A packs x rate, B after discount, C after discount and GST
    split_gst: bool
    header_style: dict[str, Any]


def make_bill(seed: int) -> Bill:
    """One made-up supplier bill, with its answer. The same seed always gives the same bill."""
    rng = random.Random(seed)
    city = rng.choice(list(_STATE))
    vendor = f"{rng.choice(_FIRST)} {rng.choice(_KIND)}"
    layout = LAYOUTS[seed % len(LAYOUTS)]
    kind = _pick_weighted(rng, [("A", 3), ("B", 4), ("C", 3)])
    split_gst = rng.random() < 0.45
    day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.choice([2026, 2026, 2027])
    style = rng.choice([f"{day:02d}/{month:02d}/{year}", f"{day:02d}-{month:02d}-{year}", f"{day:02d}.{month:02d}.{year % 100}",
                        f"{day:02d}-{_MONTH_NAMES[month - 1].title()}-{year}"])
    number = rng.choice([f"SM/26-27/{rng.randint(100, 999):04d}", f"T{rng.randint(1, 9999):06d}", f"INV-{rng.randint(1, 99999):06d}",
                         f"{rng.choice('ABCPS')}{rng.randint(1, 999999):06d}", f"{rng.randint(1, 99):02d}-{rng.randint(1, 99)}/{rng.randint(100, 9999)}"])
    lines: list[Line] = []
    sub, payable = 0.0, 0.0  # printed amounts added up, and what is owed once GST is on every line
    for _ in range(rng.randint(1, 7)):
        form, _, packs = _pick_weighted(rng, [(f, f[1]) for f in _FORM])
        name = f"{rng.choice(_SYL)}{rng.choice(_SYL)}{rng.choice(['', 'GUT', 'FLUSH', 'CET', 'ZONE'])} {rng.choice(_STRENGTH)} {form}".strip()
        qty, disc = rng.choice([5, 10, 12, 15, 20, 24, 30, 50, 60, 100]), rng.choice([0, 0, 4.76, 5, 6, 8, 10])
        mrp = round(rng.uniform(18, 900), 2)
        rate = round(mrp * rng.uniform(0.62, 0.82), 2)
        gst = rng.choice([5.0, 5.0, 12.0, 12.0, 18.0])
        gross = qty * rate
        net = gross * (1 - disc / 100)
        amount = {"A": gross, "B": net, "C": net * (1 + gst / 100)}[kind]
        sub += amount
        payable += net * (1 + gst / 100)
        free = rng.choice(["", "", "", "", str(rng.choice([1, 2, 5])), f"{qty // 10 * 10}+{rng.choice([1, 2])}" if qty >= 10 else ""])
        line = Line(
            name=name, hsn=rng.choice(_HSN), pack=rng.choice(packs), qty=str(qty), free=free,
            batch="".join(rng.choice("ABCDEFGHKLMNPRSTUVXZ0123456789") for _ in range(rng.randint(5, 8))),
            expiry=rng.choice([f"{rng.randint(1, 12):02d}/{rng.randint(27, 29)}", f"{rng.randint(1, 12):02d}/20{rng.randint(27, 29)}",
                               f"{_MONTH_NAMES[rng.randint(0, 11)]}-{rng.randint(27, 29)}"]),
            mrp=_money(mrp), rate=_money(rate), disc_pct=f"{disc:.2f}" if disc else "", amount=_money(amount),
            **({"cgst_pct": f"{gst / 2:.2f}", "sgst_pct": f"{gst / 2:.2f}"} if split_gst else {"gst_pct": f"{gst:.2f}"}),
        )
        lines.append(line)
    grand = round(payable)
    invoice = Invoice(
        vendor_name=vendor, vendor_gstin=_gstin(rng, city), vendor_dl_no=f"{rng.choice(['RJ', 'UP', 'MP', 'GJ', 'MH'])}-{city[:3].upper()}-{rng.randint(10000, 99999)}",
        vendor_phone=f"9{rng.randint(100000000, 999999999)}", vendor_address=f"{rng.randint(1, 250)}, {rng.choice(['Station Road', 'Market Chowk', 'Medical Lane', 'Civil Lines', 'Gandhi Marg'])}, {city}",
        invoice_no=number, invoice_date=style, buyer_name=rng.choice(_BUYERS), sub_total=_money(sub),
        round_off=_money(grand - payable), grand_total=_money(grand), lines=lines,
    )
    return Bill(invoice, layout, kind, split_gst, {"scribble": rng.random() < 0.18, "stamp": rng.random() < 0.3})


def _font(face: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / (_DEVANAGARI if face == "dev" else _FACE[face])), size)


# the columns of one layout: (header text, Line field or special key, width in characters/pixels share)
def _columns(bill: Bill) -> list[tuple[str, str, float]]:
    gst = [("CGST%", "cgst_pct", 5), ("SGST%", "sgst_pct", 5)] if bill.split_gst else [("GST%", "gst_pct", 5)]
    labels = {
        "hindi": {"name": "विवरण", "qty": "मात्रा", "free": "फ्री", "rate": "दर", "amount": "राशि", "batch": "बैच", "mrp": "MRP"},
    }.get(bill.layout, {})
    cols = [("Sn", "sn", 3), (labels.get("name", "Product"), "name", 30 if bill.layout == "thermal" else 22), ("HSN", "hsn", 8), ("Pack", "pack", 6),
            (labels.get("qty", "Qty"), "qty", 4), (labels.get("free", "Free"), "free", 5), (labels.get("batch", "Batch"), "batch", 8),
            ("Exp", "expiry", 8), (labels.get("mrp", "MRP"), "mrp", 8), (labels.get("rate", "Rate"), "rate", 8),
            ("Dis%", "disc_pct", 5), *gst, (labels.get("amount", "Amount"), "amount", 9)]
    if bill.layout == "thermal":  # a narrow slip drops the columns it has no room for
        cols = [c for c in cols if c[1] in ("sn", "name", "qty", "batch", "expiry", "mrp", "rate", "amount")]
    return cols


def _cells(line: Line, i: int) -> dict[str, str]:
    return {"sn": str(i + 1), **{k: str(v) for k, v in line.model_dump().items() if k != "unreadable"}}


def _cover(bill: Bill, rng: random.Random) -> tuple[int, str] | None:
    """A pen scribble or stamp hides one value on one line: it is then not readable and not in the answer."""
    if not bill.header_style["scribble"] or not bill.invoice.lines:
        return None
    return rng.randrange(len(bill.invoice.lines)), rng.choice(["amount", "batch", "rate", "qty"])


def render(bill: Bill, rng: random.Random) -> tuple[Image.Image, Invoice]:
    """The flat bill picture and the answer for it (a covered value is removed from the answer)."""
    invoice = bill.invoice.model_copy(deep=True)
    cols = _columns(bill)
    cover = _cover(bill, rng)
    mono = bill.layout in ("dotmatrix", "thermal")
    fsize = {"grid": 21, "dotmatrix": 20, "thermal": 24, "ledger": 22, "hindi": 21}[bill.layout]
    body, head, big = _font("mono" if mono else "sans", fsize), _font("monob" if mono else "sansb", fsize), _font("sansb", fsize + 16)
    unit = int(fsize * 0.62) if mono else int(fsize * 0.58)
    widths = [int(w * unit) + 10 for _, _, w in cols]
    width = max(sum(widths) + 80, 1000)
    row_h = fsize + 14
    height = 370 + row_h * (len(invoice.lines) + 3) + 260
    paper = rng.choice([(255, 255, 255), (250, 247, 238), (244, 244, 240), (255, 252, 245)])
    image = Image.new("RGB", (width, height), paper)
    d = ImageDraw.Draw(image)
    ink = rng.choice([(10, 10, 10), (25, 25, 60), (40, 40, 40)]) if bill.layout != "dotmatrix" else (30, 30, 70)
    hdr_font = _font("dev", fsize + 2) if bill.layout == "hindi" else head
    d.text((40, 24), invoice.vendor_name, font=big, fill=ink)
    d.text((40, 24 + fsize + 26), invoice.vendor_address, font=body, fill=ink)
    d.text((40, 24 + 2 * fsize + 36), f"GSTIN: {invoice.vendor_gstin}   D.L. No: {invoice.vendor_dl_no}", font=body, fill=ink)
    d.text((40, 24 + 3 * fsize + 44), f"Ph: {invoice.vendor_phone}", font=body, fill=ink)
    title = {"hindi": "टैक्स इनवॉइस / चालान"}.get(bill.layout, "GST INVOICE")
    d.text((width - 420, 30), title, font=_font("dev", fsize + 8) if bill.layout == "hindi" else head, fill=ink)
    d.text((width - 420, 70 + fsize), f"Invoice No: {invoice.invoice_no}", font=body, fill=ink)
    d.text((width - 420, 70 + 2 * fsize + 8), f"Date: {invoice.invoice_date}", font=body, fill=ink)
    d.text((40, 24 + 4 * fsize + 60), f"M/s {invoice.buyer_name}", font=head, fill=ink)
    top = 24 + 4 * fsize + 60 + fsize + 36
    grid = bill.layout in ("grid", "hindi", "ledger")
    if grid:
        d.rectangle((30, top, width - 30, top + row_h * (len(invoice.lines) + 1) + 6), outline=ink, width=2)
    x = 40
    for (title_text, _, _), w in zip(cols, widths, strict=True):
        d.text((x, top + 6), title_text, font=hdr_font, fill=ink)
        x += w
    if bill.layout == "dotmatrix":
        d.text((40, top + row_h - 6), "-" * (width // max(unit, 1)), font=body, fill=ink)
    covered: tuple[int, str] | None = None
    for i, line in enumerate(invoice.lines):
        y = top + row_h * (i + 1) + 8
        values = _cells(line, i)
        x = 40
        for (_, key, _), w in zip(cols, widths, strict=True):
            text = values.get(key, "")
            if cover and (i, key) == cover and key in values:
                d.ellipse((x - 4, y - 4, x + w - 6, y + row_h - 6), fill=(35, 35, 90))  # a pen scribble or stamp blob
                covered = cover
            else:
                d.text((x, y), text, font=body, fill=ink)
            x += w
    if covered:
        invoice.lines[covered[0]] = invoice.lines[covered[0]].model_copy(
            update={covered[1]: "", "unreadable": [covered[1]]}
        )
    y = top + row_h * (len(invoice.lines) + 1) + 30
    totals = [("Sub Total", invoice.sub_total)]
    if bill.kind != "C":  # the lines are before GST: the bill adds the tax at the foot
        totals.append(("GST Amount", _money(float(invoice.grand_total) - float(invoice.round_off) - float(invoice.sub_total))))
    for label, value in (*totals, ("Round off", invoice.round_off), ("GRAND TOTAL", invoice.grand_total)):
        d.text((width - 520, y), f"{label}: {value}", font=head if label == "GRAND TOTAL" else body, fill=ink)
        y += fsize + 12
    d.text((40, y + 10), "Goods once sold will not be taken back. Subject to local jurisdiction.", font=body, fill=ink)
    if bill.header_style["stamp"]:
        d.ellipse((width - 360, y + 40, width - 160, y + 240), outline=(40, 40, 160), width=4)  # below the totals, never over them
        d.text((width - 335, y + 110), "FOR " + invoice.vendor_name.split()[0], font=body, fill=(40, 40, 160))
    return image, invoice


def photograph(image: Image.Image, rng: random.Random, hard: bool) -> tuple[Image.Image, dict[str, Any]]:
    """What a phone photo does to a flat bill: turn, skew, shade, blur, noise and compress."""
    note: dict[str, Any] = {}
    turn = rng.choices([0, 90, 270], [0.62, 0.24, 0.14])[0]
    skew = rng.uniform(-3.5, 3.5) if rng.random() < 0.8 else 0
    note.update(turn=turn, skew=round(skew, 1))
    if skew:
        image = image.rotate(skew, expand=True, fillcolor=(230, 228, 222), resample=Image.Resampling.BICUBIC)
    if turn:
        image = image.rotate(turn, expand=True)
    w, h = image.size
    shift = int(min(w, h) * rng.uniform(0.0, 0.035 if not hard else 0.07))
    if shift:  # a little perspective: the top edge is nearer than the bottom
        image = image.transform((w, h), Image.Transform.QUAD, (shift, 0, -shift // 2, h, w + shift // 2, h, w - shift, 0),
                                resample=Image.Resampling.BICUBIC, fillcolor=(225, 222, 215))
    scale = rng.uniform(0.5, 0.9) if hard else rng.uniform(0.6, 1.0)
    image = image.resize((max(300, int(w * scale)), max(300, int(h * scale))), Image.Resampling.LANCZOS)
    if rng.random() < (0.55 if hard else 0.3):
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.3 if hard else 1.0)))
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.55 if hard else 0.75, 1.15))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.6 if hard else 0.8, 1.2))
    if rng.random() < 0.5:
        noise = Image.effect_noise(image.size, rng.uniform(8, 26)).convert("RGB")
        image = Image.blend(image, noise, 0.07 if not hard else 0.12)
    note["jpeg"] = rng.randint(28 if hard else 45, 88)
    return image, note


def build(out: Path, count: int, test: int, start: int = 0) -> dict[str, Any]:
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
    for n in range(count):
        seed = start + n
        split = "test" if n < test else "train"
        bill = make_bill(seed)
        rng = random.Random(seed * 7919 + 1)
        flat, answer = render(bill, rng)
        shot, note = photograph(flat, rng, hard=split == "test" and n % 2 == 0)
        name = f"{split}-{seed:05d}-{bill.layout}.jpg"
        shot.convert("RGB").save(out / "images" / name, "JPEG", quality=note["jpeg"])
        reply = json.dumps(answer.model_dump(exclude_defaults=True), ensure_ascii=False, separators=(",", ":"))
        rows[split].append({
            "id": f"{split}-{seed}", "image": f"images/{name}", "layout": bill.layout, "amountKind": bill.kind, "photo": note,
            "answer": answer.model_dump(exclude_defaults=True),
            "messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]},
                         {"role": "assistant", "content": [{"type": "text", "text": reply}]}],
        })
    for split, items in rows.items():
        with (out / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in items)
    summary = {"train": len(rows["train"]), "test": len(rows["test"]),
               "layouts": {k: sum(r["layout"] == k for r in rows["train"]) for k in LAYOUTS}}
    (out / "report.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1600, help="bills in all, test ones included")
    parser.add_argument("--test", type=int, default=160, help="of them, how many are held out for testing only")
    parser.add_argument("--start", type=int, default=1000, help="first seed (keeps these apart from other sets)")
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.count, args.test, args.start)))


if __name__ == "__main__":
    main()
