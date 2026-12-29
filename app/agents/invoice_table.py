"""Puts the cells of a copied bill table into the right fields, in code.

A vision model copies a table's text well but can lose its columns: two cells arrive joined ("LKH2HGD 09/2027"), an empty
cell is left out and every later value moves one place. The printed headings give the order of the columns; each value
says by its shape what it can be (a date is an expiry, "10's" is a pack); the bill's own arithmetic decides what is left.
Nothing is made up: a value that fits nowhere is left out, and `invoice_reader.check` then names what is missing.
"""

import re
from dataclasses import dataclass, field

from app.agents.invoice_reader import AMOUNT_TOLERANCE, Line, number, scheme

# heading -> field, in the order they are tried at each place. Real bills use these words in English and Hindi.
_HEADINGS: list[tuple[str, str]] = [
    ("sn", r"s\.?\s?(?:n|no|r|h)\b\.?|sr\.?\s?no\.?|sl\.?\s?no\.?|क्र\.?(?:सं\.?)?"),
    ("name", r"product(?:\s?name)?|item(?:\s?name)?|description(?:\s?of\s?goods)?|particulars?|medicine|विवरण|नाम"),
    ("hsn", r"hsn(?:\s?/?\s?sac)?(?:\s?code)?"),
    ("pack", r"pack(?:ing|age)?|pkg|unit|uom|पैक"),
    ("batch", r"batch(?:\s?no\.?)?|b\.?\s?no\.?|lot(?:\s?no\.?)?|बैच"),
    ("expiry", r"exp(?:iry|\.)?(?:\s?(?:date|dt))?\.?|एक्सपायरी|समाप्ति"),
    ("mrp", r"m\.?\s?r\.?\s?p\.?|एमआरपी"),
    ("free", r"free|fr\.?\s?qty|फ्री|फरी"),
    ("deal", r"deal|scheme|sch\.?|स्कीम"),
    ("qty", r"qty\.?|quantity|मात्रा"),
    ("rate", r"rate|p\.?\s?rate|ptr|दर"),
    ("cgst_pct", r"c\.?\s?gst\s?%?|cgst"),
    ("sgst_pct", r"s\.?\s?gst\s?%?|sgst"),
    ("disc_pct", r"dis(?:c|count)?\.?\s?%?|d\s?%|छूट"),
    ("gst_pct", r"(?:i?gst|tax|vat)\s?%?"),
    ("amount", r"(?:net\s?|total\s?|taxable\s?)?(?:amount|amt\.?|value)|total|राशि"),
]


def _bare(text: str) -> str:
    """Without Hindi vowel signs, which models misread most: "मात्रा" and "मातरा" are the same heading."""
    return "".join(c for c in text if not "\u093a" <= c <= "\u094f")


_HEADING = re.compile("|".join(f"(?P<{name}>{_bare(words)})" for name, words in _HEADINGS), re.IGNORECASE)
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]{0,6}"
_EXPIRY = re.compile(rf"(?:\d{{1,2}}|{_MONTH})\s?[-/.']\s?(?:20)?\d{{2}}|\d{{1,2}}[-/.]\d{{1,2}}[-/.](?:20)?\d{{2}}", re.IGNORECASE)
_MONEY = re.compile(r"\d[\d,]*(?:\.\d{1,3})?")
# an HSN code run into the item's name; after a space only a usual one, or "VITAMIN C 6000" would lose its strength
_STUCK_CODE = re.compile(r"(.*?[A-Za-z)/.])(\d{4,8}| (?:\d{8}|(?:30|90)\d{2}(?:\d{2})?))(?: (.+))?", re.IGNORECASE)
_LOST = "\0"  # a cell the model marked as not readable
# what it costs to say a column is empty on a row: cheap where bills often leave it empty
_EMPTY = {"sn": 0.1, "free": 0.2, "deal": 0.2, "disc_pct": 0.4, "other": 0.1, "hsn": 1.0, "pack": 1.0}
_DROP = 2.5  # ignoring something that was read
_KEEP = 60  # best part-solutions kept at each step


@dataclass
class _Way:
    cost: float = 0
    cells: dict[str, str] = field(default_factory=dict)
    lost: list[str] = field(default_factory=list)


def fields_of(columns: list[str]) -> list[str]:
    """The fields in printed order. One heading cell can hold several ("GST% Amount"); an unknown one stays as "other"."""
    order: list[str] = []
    for heading in columns:
        found = [str(m.lastgroup) for m in _HEADING.finditer(_bare(heading)) if m[0].strip()]
        order += [] if found else ["other"]
        order += [name for name in dict.fromkeys(found) if name not in order]
    return order


def _fit(name: str, value: str) -> float | None:
    """What it costs to put `value` in this column; None: it cannot be that."""
    if value == _LOST:
        return 0.3
    plain, whole = _MONEY.fullmatch(value), re.fullmatch(r"\d{1,5}(?:\.0+)?", value)
    size = number(value) if plain else None
    if name == "other":
        return 1.0
    if name == "sn":
        return 0 if re.fullmatch(r"\d{1,3}\.?", value) else None
    if name == "hsn":
        return (0 if len(value) in (4, 6, 8) else 0.8) if re.fullmatch(r"\d{4,8}", value) else None
    if name == "expiry":
        return None if not _EXPIRY.fullmatch(value) else 1.0 if plain else 0  # "08.27" can also be a price
    if name == "batch":
        if (_EXPIRY.fullmatch(value) and not plain) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9/.-]{1,19}", value):
            return None
        return 1.5 if plain and "." in value else 0.4 if plain else 0
    if name == "pack":
        if re.fullmatch(r"\d+\s?(?:[xX*]\s?\d*\s?[A-Za-z]*|['`’]?\s?[A-Za-z]{1,6})", value):
            return 0
        return 1.0 if re.fullmatch(r"\d{1,3}|[A-Za-z]{1,8}", value) else None
    if name == "qty":
        return 0 if whole else None
    if name in ("free", "deal"):
        return 0 if scheme(value) else 0.3 if whole else None
    if name.endswith("_pct"):
        size = number(value.rstrip("%")) if _MONEY.fullmatch(value.rstrip("%")) else None
        return (0 if name == "disc_pct" or size <= 28 else None) if size is not None and size <= 100 else None
    if name in ("mrp", "rate", "amount"):
        return (0 if "." in value else 0.6) if size is not None else None
    return None


def _pieces(cells: list[str], order: list[str]) -> list[tuple[str, bool]]:
    """(value, is the item's name) from left to right, with joined cells taken apart."""
    out: list[tuple[str, bool]] = []
    named = False
    for cell in cells:
        text = re.sub(r"\s+", " ", cell).strip()
        if "illegible" in text.lower() or text in ("?", "-", "--"):
            if "illegible" in text.lower():
                out.append((_LOST, False))
            continue
        if not named and re.search(r"[A-Za-z\u0900-\u097f]{3}", text) and not _EXPIRY.fullmatch(text):
            named = True
            glued = _STUCK_CODE.fullmatch(text) if "hsn" in order else None
            if glued:
                text = glued[1]
            out.append((text.strip(), True))
            rest = [glued[3]] if glued and glued[3] else []
            if glued:  # a code that lost its first digit is said to be unreadable, not passed on wrong
                code = glued[2].strip()
                out.append((code if len(code) in (4, 6, 8) and code[0] != "0" else _LOST, False))
        else:
            rest = [text]
        for part in rest:
            part = re.sub(r"(\d) ?([+*xX]) ?(?=\d)", r"\1\2", part)
            part = re.sub(r"(\d) (['`’]?[A-Za-z]{1,3})(?= |$)", r"\1\2", part)
            for word in part.split():
                pair = re.fullmatch(rf"([A-Za-z0-9]{{3,}}?)({_EXPIRY.pattern})", word, re.IGNORECASE)
                if pair and re.search("[A-Za-z]", pair[1]) and not _EXPIRY.fullmatch(word):
                    out += [(pair[1], False), (pair[2], False)]
                else:
                    out.append((word, False))
    return out


def _sense(cells: dict[str, str]) -> float:
    """What the whole row says: the amount is quantity x rate, both halves of GST are equal, MRP is not below the rate."""
    cost = 0.0
    qty, rate, mrp, amount = (number(cells.get(name)) for name in ("qty", "rate", "mrp", "amount"))
    disc = number(cells.get("disc_pct")) or 0
    halves = [number(cells.get(name)) for name in ("cgst_pct", "sgst_pct")]
    if halves[0] != halves[1]:
        cost += 2
    if mrp and rate and mrp < rate:
        cost += 1.5
    if qty and rate and amount:
        gst = number(cells.get("gst_pct")) or sum(h or 0 for h in halves)
        pair = scheme(cells.get("free", "")) or scheme(cells.get("deal", ""))
        billed = [qty, qty * pair[0] / sum(pair)] if pair else [qty]
        worths = [n * rate * part for n in billed for part in (1, 1 - disc / 100, (1 - disc / 100) * (1 + gst / 100))]
        cost += 0 if any(abs(w - amount) <= AMOUNT_TOLERANCE for w in worths) else 3
    else:
        cost += 3  # leaving one of them out must never look better than a sum that does not fit
    return cost


def place(columns: list[str], cells: list[str]) -> Line | None:
    """One printed row as a `Line`. None when it holds no item name (a total or an empty row)."""
    order = fields_of(columns)
    pieces = _pieces(cells, order)
    if not any(is_name for _, is_name in pieces):
        return None
    ways: list[list[_Way]] = [[] for _ in range(len(pieces) + 1)]  # by number of pieces used
    ways[0] = [_Way()]
    for name in order:
        after: list[list[_Way]] = [[] for _ in ways]
        for used, group in enumerate(ways):
            for way in group:
                after[used].append(_Way(way.cost + _EMPTY.get(name, 1.5), way.cells, way.lost))
                dropped = 0.0
                for index in range(used, len(pieces)):  # everything between the last value and this one is ignored
                    value, is_name = pieces[index]
                    cost = (0.0 if name == "name" else None) if is_name else None if name == "name" else _fit(name, value)
                    if cost is not None:
                        lost = way.lost + [name] if value == _LOST else way.lost
                        after[index + 1].append(_Way(way.cost + cost + dropped, {**way.cells, name: "" if value == _LOST else value}, lost))
                    if is_name:
                        break  # the name is never skipped
                    dropped += _DROP
        ways = [sorted(group, key=lambda w: w.cost)[:_KEEP] for group in after]
    whole = [_Way(w.cost + (len(pieces) - used) * _DROP, w.cells, w.lost) for used, group in enumerate(ways) for w in group if "name" in w.cells]
    if not whole:
        return Line(name=next(value for value, is_name in pieces if is_name))
    best = min(whole, key=lambda w: w.cost + _sense(w.cells))
    known = {k: v for k, v in best.cells.items() if k in Line.model_fields and k != "unreadable"}
    return Line(**known, unreadable=[name for name in best.lost if name in Line.model_fields])


def lines_of(columns: list[str], rows: list[list[str]]) -> list[Line]:
    """Every item row. A model that slides one column down by a row leaves a date over on some row: then no expiry of the
    table can be trusted, and a wrong expiry on a medicine is worse than an empty one the user is told about."""
    lines, dates = [], []
    order = fields_of(columns)
    for cells in rows:
        line = place(columns, cells)
        if line is None:
            continue
        lines.append(line)
        dates.append(sum(not is_name and bool(_EXPIRY.fullmatch(v)) and not _MONEY.fullmatch(v) for v, is_name in _pieces(cells, order)))
    # a second date is right only when the bill has a column for it (the making date) and every row fills it
    if dates and max(dates) > 1 and ("other" not in order or min(dates) != max(dates)):
        for line in lines:
            line.expiry, line.unreadable = "", [*(n for n in line.unreadable if n != "expiry"), "expiry"]
    return lines
