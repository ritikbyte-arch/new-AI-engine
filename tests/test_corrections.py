"""Every fault noted from real use must reach the next training set."""

from training.export import held_out
from training.seeds import all_seeds, corrections


def test_every_correction_is_a_seed_with_an_expected_outcome() -> None:
    noted = corrections()
    assert noted
    ids = [seed["id"] for seed in all_seeds()]
    assert len(ids) == len(set(ids))
    for case in noted:
        assert case["id"] in ids
        assert case["id"].startswith("fix-") and case["fault"] and case["turns"] and case["tool"]


def test_a_correction_is_never_held_back_from_training() -> None:
    assert not any(held_out(f"fix-{n:03}") for n in range(1, 200))
