"""The made-up bills teach and test a reader, so their answers must be right: arithmetic, GSTIN, covered values."""

import random

from app.agents.invoice_reader import check
from app.forms.validators import gstin
from evals.invoices.ocr_score import score, squash, wanted
from training import invoice_synth as synth

SEEDS = range(1000, 1060)


def test_the_same_seed_always_gives_the_same_bill() -> None:
    assert synth.make_bill(1003).invoice == synth.make_bill(1003).invoice
    assert synth.make_bill(1003).invoice != synth.make_bill(1004).invoice


def test_every_layout_is_used_and_every_supplier_gstin_has_a_correct_check_digit() -> None:
    bills = [synth.make_bill(s) for s in SEEDS]
    assert {b.layout for b in bills} == set(synth.LAYOUTS)
    for bill in bills:
        assert gstin(bill.invoice.vendor_gstin).ok, bill.invoice.vendor_gstin


def test_the_printed_amounts_agree_with_the_rates_so_the_code_check_finds_nothing_wrong() -> None:
    """If these disagreed, the model would be taught to copy numbers the reader's own checks reject."""
    for seed in SEEDS:
        bill = synth.make_bill(seed)
        checked = check(bill.invoice)
        assert not checked.warnings, (seed, checked.warnings)
        assert len(checked.lines) == len(bill.invoice.lines)


def test_a_value_hidden_by_a_scribble_is_empty_in_the_answer_and_named_unreadable() -> None:
    hidden = 0
    for seed in range(1000, 1200):
        bill = synth.make_bill(seed)
        image, answer = synth.render(bill, random.Random(seed))
        assert image.size[0] >= 1000
        for line in answer.lines:
            for name in line.unreadable:
                hidden += 1
                assert getattr(line, name) == ""
    assert hidden > 0  # the scribble case really occurs in a set this size


def test_a_photo_changes_the_picture_but_never_the_answer() -> None:
    bill = synth.make_bill(1010)
    flat, answer = synth.render(bill, random.Random(1))
    shot, note = synth.photograph(flat, random.Random(2), hard=True)
    assert shot.size != flat.size and {"turn", "skew", "jpeg"} <= set(note)
    assert answer.invoice_no == bill.invoice.invoice_no


def test_the_ocr_score_counts_a_value_found_whatever_the_spacing_and_case() -> None:
    answer = {"invoice_no": "SM/26-27/0824", "grand_total": "37166.00", "lines": [{"name": "GASORAL 625MG SYP", "batch": "TCM8V6"}]}
    rows = [{"image": "a.jpg", "layout": "grid", "photo": {"turn": 0}, "answer": answer}]
    perfect = score({"a.jpg": "Invoice sm/26-27/0824 ... 37,166.00 ... GASORAL  625MG  SYP  tcm8v6"}, rows)
    assert perfect["recall"] == 100.0 and perfect["values"] == 4
    assert score({"a.jpg": "nothing here"}, rows)["recall"] == 0.0
    assert squash("a-b, c.d") == "ABCD"
    assert len(wanted(answer)) == 4


def test_the_text_to_json_rows_use_the_exact_answer_and_skip_an_empty_read() -> None:
    import json

    from training.invoice_text_rows import SYSTEM, rows

    label = {"id": "train-1", "image": "images/a.jpg", "layout": "grid", "answer": {"invoice_no": "T1", "lines": [{"name": "X 5MG TAB"}]}}
    made = rows({"images/a.jpg": "GST INVOICE\n" + "Invoice No: T1 " * 6 + "X 5MG TAB"}, [label])
    assert len(made) == 1 and made[0]["completion"].endswith("<|eot_id|>")
    assert json.loads(made[0]["completion"].removesuffix("<|eot_id|>")) == label["answer"]
    assert SYSTEM in made[0]["prompt"] and "Invoice No: T1" in made[0]["prompt"]
    assert rows({"images/a.jpg": "  "}, [label]) == []
