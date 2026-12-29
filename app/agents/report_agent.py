"""Data agent's report tool: HIS decides which datasets and fields exist and runs the query; no SQL here."""

from datetime import date, timedelta
from typing import Any, Literal

from pydantic import BaseModel
from pydantic_ai import RunContext

from app.agents.context import Turn
from app.agents.data_agent import NO_PERMISSION, language, no_record
from app.responses import schemas as s
from app.tools.his_client import HisRejected

ROWS_FOR_MODEL = 12  # all of today's eleven figures; the screen gets every row; the model needs only enough to answer


class Filter(BaseModel):
    field: str
    op: Literal["eq", "contains", "gt", "lt"] = "eq"
    value: str


def catalog_lines(datasets: list[dict[str, Any]]) -> str:
    lines = []
    for d in datasets:
        fields = ", ".join(
            f["name"] + (" (group)" if f["group"] else "") + (" (sum)" if f["sum"] else "")
            for f in d["fields"]
        )
        lines.append(f"- {d['key']} = {d['title']}{', takes dates' if d['dated'] else ''}: {fields}")
    head = "Report datasets for run_report (each one listed here is permitted, whatever else the user lacks):"
    return head + "\n" + "\n".join(lines)


_BAD_DATE = {
    "en": "I did not understand the date. Please give it as a day, like 21-12-2026.",
    "hinglish": "Tareekh samajh nahi aayi. Din likhiye, jaise 21-12-2026.",
    "hi": "तारीख समझ नहीं आई। दिन लिखिए, जैसे 21-12-2026।",
}
_REFUSED = {
    "en": "The report could not be made: {why}",
    "hinglish": "Report nahi ban payi: {why}",
    "hi": "रिपोर्ट नहीं बन पाई: {why}",
}

_DAYS_BACK = {
    "today": 0, "aaj": 0, "आज": 0, "yesterday": 1, "kal": 1, "कल": 1,
    "last week": 7, "pichle hafte": 7, "pichhle hafte": 7, "पिछले हफ्ते": 7, "this week": 7,
}


def day_from(text: str, today: date | None = None) -> str | None:
    """YYYY-MM-DD for a date or a day word a small model passed on as it was; None when it is neither."""
    text = text.strip().lower()
    if not text:
        return ""
    if text in _DAYS_BACK:
        return ((today or date.today()) - timedelta(days=_DAYS_BACK[text])).isoformat()
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        return None


_THIS_MONTH = frozenset(["this month", "current month", "is mahine", "इस महीने"])
_LAST_MONTH = frozenset(["last month", "previous month", "pichle mahine", "pichhle mahine", "पिछले महीने"])
_WEEK = frozenset(word for word, days in _DAYS_BACK.items() if days == 7)


def _month(text: str, today: date) -> tuple[str, str] | None:
    """First and last day of a month the model named in words; this month ends today."""
    first = today.replace(day=1)
    if text in _THIS_MONTH:
        return first.isoformat(), today.isoformat()
    if text in _LAST_MONTH:
        end = first - timedelta(days=1)
        return end.replace(day=1).isoformat(), end.isoformat()
    return None


def period(from_date: str, to_date: str, today: date | None = None) -> tuple[str, str] | None:
    """The dates HIS gets ("" = HIS's own default), or None when a word is not a date.

    The model passes the user's words on ("last month"); the code does the calendar.
    """
    today = today or date.today()
    start_word, end_word = from_date.strip().lower(), to_date.strip().lower()
    from_month, to_month = _month(start_word, today), _month(end_word, today)
    start = from_month[0] if from_month else day_from(start_word, today)
    end = to_month[1] if to_month else day_from(end_word, today)
    if start is None or end is None:
        return None
    if from_month and not end_word:
        end = from_month[1]
    if to_month and not start_word:
        start = to_month[0]
    return start, "" if end_word in _WEEK else end


async def run_report(
    ctx: RunContext[Turn],
    dataset: str,
    filters: list[Filter] | None = None,
    group_by: str = "",
    sum_field: str = "",
    from_date: str = "",
    to_date: str = "",
) -> str:
    """Count, total or list rows of a report dataset ("is mahine kitne PO", "vendor wise GRN amount",
    "aaj ki pharmacy sale", "paracetamol ka stock"). todayActivity has today's OPD visits, admissions,
    discharges, lab samples and results, and collection; it has no other day. opdPatient is OPD visits (takes dates; for today pass today's date as both). labTest is lab and radiology tests with their stage (takes dates). ipdBill is current inpatients' bills. admittedPatient is the current inpatients: the user sees the list,
    you only get counts, so never name or guess a patient. lowStock lists items below their reorder level (no filter needed). availableBeds lists free beds by
    type and ward; it says nothing about who is in the others. For item stock filter item contains the item or salt name.
    Never guess which item was meant: if HIS asks which one, ask the user.

    Args:
        dataset: a dataset key listed in the context. Use only listed field names.
        filters: conditions, all must match.
        group_by: a field marked (group), for "wise" questions.
        sum_field: a field marked (sum), for totals.
        from_date: YYYY-MM-DD (or today, yesterday, last week, this month, last month), only for datasets that take dates; empty means the last 30 days.
        to_date: YYYY-MM-DD (or today, yesterday, this month, last month); empty means today.
    """
    turn = ctx.deps
    if dataset in turn.blocked:
        return turn.note("This patient report is off until the hospital approves it for the current model.")
    if not turn.can(f"{dataset}.read"):
        turn.scope = "no_permission"
        return NO_PERMISSION
    turn.dataset = dataset
    dates = period(from_date, to_date)
    if dates is None:
        turn.nothing = _BAD_DATE[language(turn, turn.message)]
        return turn.note("The date is not a date. Ask the user for it as a day, like 2026-12-21, or say today/yesterday.")
    from_date, to_date = dates
    try:
        report = await turn.his.report(
            {
                "dataset": dataset,
                "filters": [{**f.model_dump(), "value": turn.masker.unmask(f.value)} for f in filters or []],
                "groupBy": group_by,
                "sumField": sum_field,
                "from": from_date or None,
                "to": to_date or None,
            }
        )
    except HisRejected as refused:  # "which item?" is for the model to ask, in the user's language
        turn.nothing = _REFUSED[language(turn, turn.message)].format(why=refused.message)
        return turn.note(f"HIS could not run this report: {refused.message}")
    columns, rows, total = report["columns"], report["rows"], report["total"]
    head = f"{report['title']}: {total} matching rows"
    if report.get("sum") is not None:
        head += f", total {sum_field} = {report['sum']}"
    if not total:
        searched = ", ".join(f.value for f in filters or [])  # a wrong search must be visible, not read as "none in stock"
        turn.nothing = no_record(turn, f'{report["title"]} ("{searched}")' if searched else report["title"])
        return turn.note(head + ".")
    lines = report["lines"]  # rows, or groups, before HIS cut the list
    title = report["title"]
    if lines > len(rows):
        title += f" · first {len(rows)} of {lines}"
        head += f"; only the first {len(rows)} of {lines} lines are shown, say so"
    turn.show(s.Table(title=title, columns=columns, rows=rows, total=lines))
    if report.get("patient") and not group_by:
        return turn.note(f"{head}. The patient list is shown to the user; you are not given its rows.")
    first = "\n".join(" | ".join(row) for row in rows[:ROWS_FOR_MODEL])
    return turn.note(f"{head}. A table is shown ({len(rows)} lines).\n{' | '.join(columns)}\n{first}")
