import pytest

from app.knowledge.search import search
from app.orchestration import lay_reports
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


@pytest.mark.parametrize(
    "from_date, to_date, expected",
    [
        ("this month", "this month", ("2026-12-01", "2026-12-28")),  # what v4.1 sends for "is mahine"
        ("is mahine", "", ("2026-12-01", "2026-12-28")),
        ("इस महीने", "today", ("2026-12-01", "2026-12-28")),
        ("last month", "last month", ("2026-11-01", "2026-11-30")),
        ("Last Month", "", ("2026-11-01", "2026-11-30")),  # not up to today
        ("pichle mahine", "today", ("2026-11-01", "2026-12-28")),  # "from last month until today"
        ("पिछले महीने", "पिछले महीने", ("2026-11-01", "2026-11-30")),
        ("", "last month", ("2026-11-01", "2026-11-30")),
        ("last month", "this month", ("2026-11-01", "2026-12-28")),
        ("last week", "last week", ("2026-12-21", "")),
        ("yesterday", "yesterday", ("2026-12-27", "2026-12-27")),
        ("2026-12-03", "", ("2026-12-03", "")),
        ("", "", ("", "")),
        ("next tuesday", "", None),
        ("this month", "soon", None),
    ],
)
def test_the_period_of_a_report(from_date: str, to_date: str, expected: tuple[str, str] | None) -> None:
    from datetime import date

    from app.agents.report_agent import period

    assert period(from_date, to_date, date(2026, 12, 28)) == expected


def test_last_month_in_january_is_december_of_the_year_before() -> None:
    from datetime import date

    from app.agents.report_agent import period

    assert period("last month", "", date(2027, 1, 5)) == ("2026-12-01", "2026-12-31")


async def test_this_months_report_reaches_hIS(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    """Live chat 2026-12-28: "Is mahine ke GRN" was refused before HIS saw it, and no table was shown."""
    from datetime import date

    call = {"dataset": "purchaseOrder", "from_date": "this month", "to_date": "this month"}
    script.steps = [[("run_report", call)], "Details neeche hain."]

    reply = await engine.handle(REPORTER, Request("Is mahine ke PO"))

    today = date.today()
    assert his.report_queries[0]["from"] == today.replace(day=1).isoformat()
    assert his.report_queries[0]["to"] == today.isoformat()
    assert reply.text == "Details neeche hain." and reply.components[0].type == "table"


EMPTY = {"title": "Goods received · 01-12-2026 to 28-12-2026", "columns": [], "rows": [], "total": 0, "lines": 0}


@pytest.mark.parametrize(
    "question, claim, said",
    [
        ("is mahine ke GRN dikhao", "Details neeche hain.", "koi record nahi mila"),
        ("show the goods received", "Here are the details.", "no record found"),
        ("इस महीने का माल दिखाओ", "जानकारी नीचे है।", "कोई रिकॉर्ड नहीं मिला"),
    ],
)
async def test_an_empty_report_is_never_called_details_below(
    engine: Orchestrator, script: Script, his: FakeHis, question: str, claim: str, said: str
) -> None:
    his.reports = [EMPTY]
    script.steps = [[("run_report", {"dataset": "purchaseOrder"})], claim]

    reply = await engine.handle(REPORTER, Request(question))

    assert said in reply.text and "01-12-2026" in reply.text and claim not in reply.text


async def test_a_refused_report_is_never_called_details_below(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    his.report_refusal = "Ask for at most one year."
    script.steps = [[("run_report", {"dataset": "purchaseOrder"})], "Details neeche hain."]

    reply = await engine.handle(REPORTER, Request("saare PO dikhao"))

    assert "Ask for at most one year." in reply.text and "neeche" not in reply.text


async def test_an_unknown_date_is_never_called_details_below(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("run_report", {"dataset": "purchaseOrder", "from_date": "next tuesday"})], "Details neeche hain."]

    reply = await engine.handle(REPORTER, Request("agle mangal ke PO dikhao"))

    assert "tareekh" in reply.text.lower() and "neeche" not in reply.text


async def test_a_vendor_that_does_not_exist_is_said_to_be_missing(engine: Orchestrator, script: Script) -> None:
    """Live chat 2026-12-28: "Details neeche hain." for a vendor HIS does not have."""
    script.steps = [[("search_vendor", {"name": "Zenith Lifeline Pharma"})], "Details neeche hain."]

    reply = await engine.handle(REPORTER, Request("Zenith Lifeline Pharma vendor ka phone number batao"))

    assert "Zenith Lifeline Pharma" in reply.text and "koi record nahi mila" in reply.text
    assert [c.type for c in reply.components] == ["buttons"]  # "Add this vendor" stays


@pytest.mark.parametrize("text", ["Koi item reorder level se neeche nahi hai.", "Koi vendor nahi mila."])
async def test_an_honest_empty_answer_is_kept(engine: Orchestrator, script: Script, his: FakeHis, text: str) -> None:
    his.reports = [EMPTY]
    script.steps = [[("run_report", {"dataset": "purchaseOrder"})], text]

    assert (await engine.handle(REPORTER, Request("dikhao kya hai"))).text == text


@pytest.mark.parametrize(("said", "item"), [
    ("dolo 650 ka stock batao", "dolo 650"), ("DOLO 650MG TAB ka stock dikhao", "DOLO 650MG"), ("abhi crocin 500 ka stock check karke batao", None),
    ("department wise stock dikhao", None), ("ICU ka stock dikhao", None), ("rack B-02 ka stock dikhao", None), ("stock batao", None),
])
def test_the_stock_of_a_named_strength_is_read_by_code(said: str, item: str | None) -> None:
    """Live 2026-12-28: in a long chat v4.1 searched wrongly and said "no record" for an item with 868 in stock."""
    found = lay_reports.match(said)
    assert (found.filters[0].value if isinstance(found, lay_reports.Report) else None) == item


async def test_no_record_says_what_was_searched(engine: Orchestrator, script: Script, his: FakeHis) -> None:
    his.reports = [{"title": "Item stock", "columns": [], "rows": [], "total": 0, "lines": 0}]
    script.steps = [[("run_report", {"dataset": "itemStock", "filters": [{"field": "item", "op": "contains", "value": "Dolo 65"}]})], "Details neeche hain."]
    reply = await engine.handle(identity(ALL_CAPS | {"itemStock.read"}), Request("dolo wali tablet store mein hai kya"))
    assert "Dolo 65" in reply.text and "nahi mila" in reply.text
