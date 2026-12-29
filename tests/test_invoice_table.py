"""The cells of a copied table go to the right fields. Every row below is what Patram 1.5 really answered for a made-up bill."""

import pytest

from app.agents.invoice_reader import iso_day, iso_month
from app.agents.invoice_table import fields_of, lines_of, place

GRID = ["Sn", "Product", "HSN", "Pack", "Qty", "Free", "Batch", "Exp", "MRP", "Rate", "Dis%", "GST% Amount"]
LEDGER = ["Sn", "Product", "HSN", "Pack", "Qty", "Free", "Batch", "Exp", "MRP", "Rate", "Dis%", "CGST", "SGST", "Amount"]
HINDI = ["Sn", "विवरण", "HSN", "Pack", "मात्रा फरी", "बैच", "Exp", "MRP", "दर", "Dis%", "CGST%SGST%राशि"]


def test_headings_give_the_order_also_when_two_are_joined() -> None:
    assert fields_of(GRID)[-3:] == ["disc_pct", "gst_pct", "amount"]
    assert fields_of(HINDI) == ["sn", "name", "hsn", "pack", "qty", "free", "batch", "expiry", "mrp", "rate", "disc_pct", "cgst_pct", "sgst_pct", "amount"]
    assert fields_of(["S.No", "Item Description", "Mfg", "B.No.", "Exp.Date", "M.R.P.", "Net Amt"]) == ["sn", "name", "other", "batch", "expiry", "mrp", "amount"]


@pytest.mark.parametrize(("columns", "cells", "want"), [
    (GRID, ["1", "ESSOLENCEET 250MG CAP", "300420", "1*10", "60", "1", "LKH2HGD 09/2027", "720.79", "463.85", "5.00", "12.00", "26439.45"],
     {"qty": "60", "free": "1", "batch": "LKH2HGD", "expiry": "09/2027", "mrp": "720.79", "rate": "463.85", "disc_pct": "5.00", "gst_pct": "12.00", "amount": "26439.45"}),
    (GRID, ["4", "VENZLEXGUT 25MG CAP", "30049036 10'C", "60", "", "MRGHD1D10/29", "439.83", "277.34", "8.00", "18.00", "16640.40"],
     {"hsn": "30049036", "pack": "10'C", "qty": "60", "free": "", "batch": "MRGHD1D", "expiry": "10/29", "rate": "277.34"}),
    (LEDGER, ["2", "MORLEXCT 50MG TAB 30045020", "10's", "", "10", "", "8KX0V", "AUG-29", "775.06", "520.13", "9.00", "9.00", "6137.53"],
     {"name": "MORLEXCT 50MG TAB", "hsn": "30045020", "pack": "10's", "qty": "10", "batch": "8KX0V", "disc_pct": "", "cgst_pct": "9.00", "sgst_pct": "9.00", "amount": "6137.53"}),
    (LEDGER, ["5", "LOCASIGUT 200MG/5ML CAP30049011 1*10", "15", "", "", "LTVMUFS", "JAN-28", "29.70", "19.72", "5.00", "2.50", "2.50", "295.80"],
     {"name": "LOCASIGUT 200MG/5ML CAP", "hsn": "30049011", "pack": "1*10", "qty": "15", "batch": "LTVMUFS", "disc_pct": "5.00"}),
    (HINDI, ["2", "VEXCALGUT 50MG INJ", "30045020", "1VIAL", "20", "20+2", "OPBPNHP", "FEB-28", "625.35", "490.60", "6.00", "9.00", "9.00", "10883.47"],
     {"qty": "20", "free": "20+2", "batch": "OPBPNHP", "expiry": "FEB-28", "rate": "490.60", "amount": "10883.47"}),
    (["Item", "Rate", "MRP", "Qty", "Amount"], ["DOLO 650", "10.00", "15.00", "10", "100.00"], {"rate": "10.00", "mrp": "15.00", "qty": "10"}),
])
def test_joined_and_moved_cells_go_back_to_their_column(columns: list[str], cells: list[str], want: dict[str, str]) -> None:
    line = place(columns, cells)
    assert line is not None
    assert {key: getattr(line, key) for key in want} == want


def test_a_value_the_model_could_not_read_is_named_not_guessed() -> None:
    line = place(["Sn", "Product", "Qty", "Batch", "Exp", "MRP", "Rate", "Amount"],
                 ["3", "OPEALE 40MG TAB", "10", "<illegible_complete></illegible_complete>", "08/2028", "457.47", "358.62", "3586.20"])
    assert line is not None and line.batch == "" and line.unreadable == ["batch"] and line.expiry == "08/2028"


def test_a_missing_value_is_left_empty_and_the_others_stay() -> None:
    line = place(GRID, ["1", "ABC TAB", "300420", "1*10", "LKH2HGD", "09/2027", "720.79", "463.85", "5.00", "12.00", "26439.45"])
    assert line is not None and line.qty == "" and line.batch == "LKH2HGD" and line.amount == "26439.45"


@pytest.mark.parametrize("cells", [[], ["", ""], ["1", "2", "3.00"]])
def test_a_row_without_a_name_is_no_item(cells: list[str]) -> None:
    assert place(GRID, cells) is None


def test_a_strange_table_never_crashes_or_takes_long() -> None:
    line = place(["x"] * 40, ["SOME ITEM", *["12.00 13.00"] * 40])
    assert line is not None and line.name == "SOME ITEM"


def test_an_expiry_that_slid_to_another_row_empties_the_column_and_says_so() -> None:
    """Really answered for a sideways thermal bill: 12/2028 belongs to the second item."""
    columns = ["Sh", "Product", "Qty", "Batch", "Exp", "MRP", "Rate", "Amount"]
    lines = lines_of(columns, [["1", "KELIROSEGUT 100MG SYP", "100", "G5455PXK AUG-27", "12/2028", "240.77", "171.29", "17129.00"],
                               ["2", "NUVORAZONE 500MG TAB", "100", "S3420", "08/2028", "697.93", "449.19", "44919.00"]])
    assert [(line.expiry, line.unreadable) for line in lines] == [("", ["expiry"]), ("", ["expiry"])]
    assert [line.batch for line in lines] == ["G5455PXK", "S3420"]


@pytest.mark.parametrize(("printed", "month"), [("AUG-28", "2028-08"), ("Mar 2027", "2027-03"), ("sept.27", "2027-09"), ("DEC'26", "2026-12"),
                                                ("09/2027", "2027-09"), ("MAY", ""), ("ABC-27", ""), ("MARCHING-27", "")])
def test_an_expiry_printed_with_the_month_in_letters_is_understood(printed: str, month: str) -> None:
    assert iso_month(printed) == month


@pytest.mark.parametrize(("printed", "day"), [("16-Mar-2026", "2026-03-16"), ("02 Jan 26", "2026-01-02"), ("06/09/26", "2026-09-06"),
                                              ("31-Feb-2026", ""), ("16-Xyz-2026", ""), ("45/09/26", "")])
def test_a_bill_date_with_letters_or_a_short_year_is_understood(printed: str, day: str) -> None:
    assert iso_day(printed) == day


def test_a_bill_that_prints_the_making_date_too_keeps_its_expiry() -> None:
    columns = ["Item", "Batch", "Mfg Dt", "Exp Dt", "Qty", "Rate", "Amount"]
    lines = lines_of(columns, [["ABC TAB", "B12X", "01/2025", "12/2027", "10", "5.00", "50.00"], ["XYZ CAP", "C34Y", "02/2025", "01/2028", "2", "5.00", "10.00"]])
    assert [(line.batch, line.expiry, line.unreadable) for line in lines] == [("B12X", "12/2027", []), ("C34Y", "01/2028", [])]


@pytest.mark.parametrize("heading", ["मात्रा फ्री", "मातरा फूरी", "मातरा फरी"])
def test_hindi_headings_are_known_also_when_a_vowel_sign_is_misread(heading: str) -> None:
    assert fields_of(["विवरण", heading, "बैच", "राशी"]) == ["name", "qty", "free", "batch", "amount"]


@pytest.mark.parametrize(("printed", "name", "hsn", "lost"), [
    ("VITAMIN C 6000", "VITAMIN C 6000", "", []), ("UPRISE D3 60000", "UPRISE D3 60000", "", []), ("ABC 50MG TAB 3004", "ABC 50MG TAB", "3004", []),
    ("KELOCETZONE 100MG CAP00420", "KELOCETZONE 100MG CAP", "", ["hsn"]), ("OPEMORZONE 100MG TAB0045020", "OPEMORZONE 100MG TAB", "", ["hsn"])])
def test_a_code_stuck_to_the_name_is_taken_off_and_a_strength_is_not(printed: str, name: str, hsn: str, lost: list[str]) -> None:
    line = place(["Item", "HSN", "Qty", "Rate", "Amount"], [printed, "10", "5.00", "50.00"])
    assert line is not None and (line.name, line.hsn, line.unreadable, line.qty) == (name, hsn, lost, "10")


def test_the_hindi_word_for_expiry_heads_the_expiry_column() -> None:
    assert fields_of(["बैच नं.", "समाप्ति", "MRP"]) == ["batch", "expiry", "mrp"]


def test_a_heading_that_says_particular_heads_the_item_column() -> None:
    columns = ["S1", "Batch No.", "Exp.", "Particular", "Qty.", "Rate", "M.R.P."]
    line = place(columns, ["1", "AB12", "02/28", "ZEN TAB", "20", "10.00", "15.00"])
    assert line is not None and (line.name, line.batch, line.expiry, line.qty, line.rate, line.mrp) == ("ZEN TAB", "AB12", "02/28", "20", "10.00", "15.00")
