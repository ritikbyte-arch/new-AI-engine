"""The field-by-field invoice score: a value in the wrong field is wrong, and an invented one is counted."""

from evals.invoices.text_fields import TEST_SEED, score
from training.invoice_text_rows import FIRST_SEED, written

WANT = {"vendor_name": "PRIYA PHARMA", "grand_total": "51964.00",
        "lines": [{"name": "ZORVEX 5MG TAB", "qty": "10", "batch": "AB12", "expiry": "05/28"}]}


def test_a_perfect_answer_scores_full_even_when_a_number_loses_its_zeros() -> None:
    got = {**WANT, "grand_total": 51964.0}
    result = score([(got, WANT)])
    assert result["right"] == 100 and result["lineCountRight"] == 1 and result["invented"] == 0


def test_batch_and_expiry_swapped_is_two_wrong_fields() -> None:
    got = {**WANT, "lines": [{"name": "ZORVEX 5MG TAB", "qty": "10", "batch": "05/28", "expiry": "AB12"}]}
    result = score([(got, WANT)])
    assert result["byField"]["line.batch"] == 0 and result["byField"]["line.expiry"] == 0


def test_a_value_the_bill_does_not_have_is_counted_as_invented() -> None:
    got = {**WANT, "invoice_no": "INV-1", "lines": [*WANT["lines"], {"name": "MADE UP TAB"}]}
    assert score([(got, WANT)])["invented"] == 2


def test_an_answer_of_the_wrong_shape_does_not_break_the_score() -> None:
    assert score([({"lines": "none"}, WANT), ({}, WANT)])["right"] == 0


def test_the_test_bills_are_not_training_bills() -> None:
    assert {row["seed"] for row in written(50)} <= {f"invt-{seed}" for seed in range(FIRST_SEED, FIRST_SEED + 50)}
    assert TEST_SEED + 10_000 < FIRST_SEED
