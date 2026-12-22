import pytest

from app.knowledge.search import search
from app.orchestration.orchestrator import Orchestrator, Request
from tests.conftest import ALL_CAPS, Script, identity
from tests.fake_his import FakeHis

REPORTER = identity(ALL_CAPS | {"purchaseOrder.read"})


async def test_report_shows_the_table_and_answers_from_its_totals(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    script.steps = [
        [("run_report", {"dataset": "purchaseOrder", "group_by": "vendorName", "sum_field": "netAmount"})],
        "Is mahine 3 PO hain, total 600.",
    ]

    reply = await engine.handle(REPORTER, Request("is mahine vendor wise PO amount"))

    assert reply.text == "Is mahine 3 PO hain, total 600."
    table = reply.components[0]
    assert table.type == "table" and table.rows[0] == ["Sharma Medicals", "2", "300"]
    assert table.total == 5 and table.title.endswith("first 2 of 5")
    assert his.report_queries[0]["groupBy"] == "vendorName"
    assert "purchaseOrder = Purchase orders" in script.seen[0]


async def test_two_reports_in_one_question_show_two_tables(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    second = {"title": "Goods received", "columns": ["Status"], "rows": [["Posted"]], "total": 1, "lines": 1}
    his.reports = [None, second]
    call = ("run_report", {"dataset": "purchaseOrder"})
    script.steps = [[call], [call], "Dono tables neeche hain."]

    reply = await engine.handle(REPORTER, Request("PO aur GRN dono batao"))

    assert [c.title.split(" · ")[0] for c in reply.components if c.type == "table"] == [
        "Purchase orders",
        "Goods received",
    ]


async def test_report_is_refused_without_the_screens_right(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    # the model is not even offered the tool, so calling it can never reach HIS
    script.steps = ["Aapke role mein iska access nahi hai."]

    await engine.handle(identity(), Request("kitne PO bane"))

    assert his.report_queries == []
    assert "Report datasets" not in script.seen[0]


async def test_how_to_answer_names_its_source(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("search_help", {"query": "add vendor"})], "Vendor Master kholiye aur New Vendor dabaiye."]

    reply = await engine.handle(identity(), Request("vendor kaise banate hain"))

    assert "Source: " in reply.text


async def test_screen_errors_reach_the_model_as_masked_data(engine: Orchestrator, script: Script) -> None:
    script.steps = ["GSTIN sahi format mein likhiye."]

    await engine.handle(identity(), Request("ye error kyun", errors=["Contact 9829012345 already exists"]))

    assert "Errors shown on screen" in script.seen[0]
    assert "9829012345" not in script.seen[0]


async def test_a_refused_report_goes_back_to_the_model_to_ask_the_user(
    engine: Orchestrator, script: Script, his: FakeHis
) -> None:
    his.report_refusal = "9 items match. Ask which one: Para 500, Para 650"
    stock = {"dataset": "itemStock", "filters": [{"field": "item", "op": "contains", "value": "para"}]}
    script.steps = [[("run_report", stock)], "Kaunsa item: Para 500 ya Para 650?"]

    reply = await engine.handle(identity(ALL_CAPS | {"itemStock.read"}), Request("para ka stock"))

    assert reply.text == "Kaunsa item: Para 500 ya Para 650?"
    assert not reply.components


async def test_low_stock_is_offered_only_with_its_right(engine: Orchestrator, script: Script) -> None:
    script.steps = ["Aapke role mein iska access nahi hai."]

    await engine.handle(identity(), Request("low stock medicine"))

    lacks = script.seen[0].split("User lacks:")[1]
    assert "lowStock.read" in lacks


@pytest.mark.parametrize(
    ("question", "source"),
    [
        ("rack kaise banaye", "rack_master.md"),
        ("low stock medicine kaise dekhe", "assistant.md"),
        ("patient list kyon nahi dikh rahi", "assistant.md"),
    ],
)
def test_help_covers_what_the_assistant_offers(question: str, source: str) -> None:
    assert search(question)[0].source == source


@pytest.mark.parametrize(
    "word, days_back",
    [("today", 0), ("aaj", 0), ("yesterday", 1), ("kal", 1), ("आज", 0)],
)
async def test_a_day_word_is_turned_into_a_date_before_it_reaches_hIS(
    engine: Orchestrator, script: Script, his: FakeHis, word: str, days_back: int
) -> None:
    """Live chat 2026-12-21: "aaj kitne OPD bill" failed because the model passed a word, not a date."""
    from datetime import date, timedelta

    script.steps = [[("run_report", {"dataset": "purchaseOrder", "from_date": word, "to_date": word})], "Ok."]
    await engine.handle(REPORTER, Request("aaj ke PO"))
    expected = (date.today() - timedelta(days=days_back)).isoformat()
    assert his.report_queries[0]["from"] == expected and his.report_queries[0]["to"] == expected


async def test_a_date_that_is_not_one_is_not_sent_to_hIS(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    script.steps = [[("run_report", {"dataset": "purchaseOrder", "from_date": "next tuesday"})], "Date batayein."]
    await engine.handle(REPORTER, Request("PO dikhao"))
    assert his.report_queries == []


async def test_last_week_means_the_last_seven_days(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    from datetime import date, timedelta

    script.steps = [[("run_report", {"dataset": "purchaseOrder", "from_date": "pichle hafte"})], "Ok."]
    await engine.handle(REPORTER, Request("pichle hafte ke PO"))
    assert his.report_queries[0]["from"] == (date.today() - timedelta(days=7)).isoformat()
    assert his.report_queries[0]["to"] is None
