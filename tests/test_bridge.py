"""The Modal bridge keeps the model warm in working hours only, so the first answer is not a 2.5 minute cold start."""

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("colab_bridge", Path(__file__).parents[1] / "scripts" / "colab_bridge.py")
assert SPEC and SPEC.loader
bridge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bridge)


def test_it_keeps_warm_only_inside_the_hours() -> None:
    assert bridge.keep_warm_now("8-21", 9)
    assert bridge.keep_warm_now("8-21", 20)
    assert not bridge.keep_warm_now("8-21", 21)
    assert not bridge.keep_warm_now("8-21", 3)


def test_hours_that_cross_midnight_work() -> None:
    assert bridge.keep_warm_now("20-6", 23) and bridge.keep_warm_now("20-6", 2)
    assert not bridge.keep_warm_now("20-6", 12)


def test_off_and_nonsense_mean_never_warm() -> None:
    for setting in ("off", "", "0", "abc", "8-x", "25-30"):
        assert not bridge.keep_warm_now(setting, 10), setting


def test_the_ping_is_sooner_than_modals_five_minute_scale_down() -> None:
    assert bridge.PING_SECONDS < 300
