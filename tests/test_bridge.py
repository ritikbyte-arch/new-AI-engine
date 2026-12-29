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


def test_ocr_goes_to_this_computer_when_asked_and_everything_else_to_the_model() -> None:
    model, local = "https://model.example", "http://127.0.0.1:11510"
    assert bridge.destination("/ocr", model, local) == local + "/ocr"
    assert bridge.destination("/v1/chat/completions", model, local) == model + "/v1/chat/completions"
    assert bridge.destination("/ocr", model, "") == model + "/ocr"  # no local reader: the model server's own route


def test_only_the_ocr_route_is_redirected() -> None:
    model, local = "https://model.example", "http://127.0.0.1:11510"
    for path in ("/ocr2", "/v1/ocr", "/ocrx/ocr", "/"):
        assert bridge.destination(path, model, local) == model + path
