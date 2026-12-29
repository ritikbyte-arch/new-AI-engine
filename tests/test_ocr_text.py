"""The simulated OCR text and its answers (training/ocr_text.py): the answer may only hold what the text holds."""

import json
import re
from typing import Any

from app.agents.invoice_reader import Invoice
from training import invoice_text_rows, ocr_text

SAMPLES = [ocr_text.make(seed) for seed in range(500_000, 500_400)]


def squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def values(answer: dict[str, Any]) -> list[str]:
    head = [str(v) for k, v in answer.items() if k not in ("lines", "unreadable")]
    return head + [str(v) for line in answer.get("lines", []) for k, v in line.items() if k != "unreadable"]


def test_every_value_in_an_answer_is_in_the_text_the_model_reads() -> None:
    """A value the OCR lost or misread must never be "corrected" in the answer: that would teach guessing."""
    for sample in SAMPLES:
        text = squash(sample.text)
        for value in values(sample.answer):
            assert squash(value) in text, (sample.seed, value)


def test_a_lost_value_is_named_unreadable_and_left_out() -> None:
    lost = [s for s in SAMPLES if "invoice_no" in s.answer.get("unreadable", [])]
    assert len(lost) >= 30
    for sample in lost:
        assert "invoice_no" not in sample.answer
    for sample in SAMPLES:
        for line in sample.answer.get("lines", []):
            assert not set(line.get("unreadable", [])) & set(line), sample.seed


def test_the_same_seed_gives_the_same_bill_and_answers_fit_the_reader() -> None:
    assert ocr_text.make(500_001) == ocr_text.make(500_001)
    for sample in SAMPLES:
        Invoice.model_validate(sample.answer)


def test_every_shape_the_real_ocr_produces_is_taught() -> None:
    shapes = {s.shape for s in SAMPLES}
    assert shapes >= {"rows", "blocks", "columns", "not_a_bill"}
    fused = [s for s in SAMPLES if re.search(r"(TAB|CAP|SYP|INJ)\d{4,}", s.text)]
    assert len(fused) >= 20  # "TAB30049011": name and HSN printed into each other
    assert any("विवरण" in s.text or "मात्रा" in s.text for s in SAMPLES)
    assert max(len(s.answer.get("lines", [])) for s in SAMPLES) >= 12


def test_a_manufacturer_column_is_passed_over_and_a_pack_fits_its_item() -> None:
    assert any(re.search(r"\b(Mfr|Mfg|Co\.|MFR\.)", s.text) for s in SAMPLES)
    for sample in SAMPLES:
        for line in sample.answer.get("lines", []):
            assert "maker" not in line and "maker" not in line.get("unreadable", [])
            if line.get("name", "").endswith(" TAB") and "pack" in line:
                assert "ML" not in line["pack"], sample.seed


def test_a_page_that_is_not_a_bill_gives_no_lines_and_no_supplier() -> None:
    others = [s for s in SAMPLES if s.shape == "not_a_bill"]
    assert len(others) >= 5
    for sample in others:
        assert not sample.answer.get("lines") and "vendor_name" not in sample.answer


def test_an_order_printed_on_the_bill_does_not_change_the_answer() -> None:
    told = [s for s in SAMPLES if "ignore" in s.text.lower()]
    assert told
    for sample in told:
        assert sample.answer["lines"] and "ignore" not in json.dumps(sample.answer).lower()


def test_real_ocr_rows_keep_only_what_the_ocr_text_holds() -> None:
    """The true bill says 30049011; the OCR lost it. The training answer must not hold it."""
    label = {"id": "x", "image": "a.jpg", "layout": "grid", "answer": {
        "vendor_name": "PRIYA PHARMA", "invoice_no": "INV-7", "grand_total": "120.00",
        "lines": [{"name": "ZORVEX 5MG TAB", "hsn": "30049011", "qty": "10", "batch": "AB12"}]}}
    text = "PRIYA PHARMA\n1 ZORVEX 5MG TAB 10 AB12\nGRAND TOTAL: 120.00 and more text here"
    (row,) = invoice_text_rows.rows({"a.jpg": text}, [label])
    answer = json.loads(row["completion"].removesuffix("<|eot_id|>"))
    assert "invoice_no" not in answer and "invoice_no" in answer["unreadable"]
    assert "hsn" not in answer["lines"][0] and answer["lines"][0]["unreadable"] == ["hsn"]
    assert answer["lines"][0]["batch"] == "AB12"


def test_an_unusable_read_is_not_taught() -> None:
    label = {"id": "x", "image": "a.jpg", "layout": "grid", "answer": {
        "vendor_name": "PRIYA PHARMA", "lines": [{"name": f"ITEM {i}", "qty": "10", "batch": f"ZZ{i}9"} for i in range(4)]}}
    text = "PRIYA PHARMA\nGSTIN and then nothing the reader could make out on this page at all"
    assert invoice_text_rows.rows({"a.jpg": text}, [label]) == []
