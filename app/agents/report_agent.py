"""Data agent's report tool: HIS decides which datasets and fields exist and runs the query; no SQL here."""

from datetime import date, timedelta
from typing import Any, Literal

from pydantic import BaseModel
from pydantic_ai import RunContext

from app.agents.context import Turn
from app.agents.data_agent import NO_PERMISSION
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


_DAYS_BACK = {
    "today": 0, "aaj": 0, "आज": 0, "yesterday": 1, "kal": 1, "कल": 1,
    "last week": 7, "pichle hafte": 7, "pichhle hafte": 7, "पिछले हफ्ते": 7, "this week": 7,
}


def day_from(text: str) -> str | None:
    """YYYY-MM-DD for a date or a day word a small model passed on as it was; None when it is neither."""
    text = text.strip().lower()
    if not text:
        return ""
    if text in _DAYS_BACK:
        return (date.today() - timedelta(days=_DAYS_BACK[text])).isoformat()
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        return None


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
        from_date: YYYY-MM-DD (or today, yesterday, last week), only for datasets that take dates; empty means the last 30 days.
        to_date: YYYY-MM-DD (or today, yesterday); empty means today.
    """
    turn = ctx.deps
    if dataset in turn.blocked:
        return turn.note("This patient report is off until the hospital approves it for the current model.")
    if not turn.can(f"{dataset}.read"):
        turn.scope = "no_permission"
        return NO_PERMISSION
    turn.dataset = dataset
    start, end = day_from(from_date), day_from(to_date)
    if start is None or end is None:
        return turn.note("The date is not a date. Ask the user for it as a day, like 2026-12-21, or say today/yesterday.")
    from_date, to_date = start, "" if to_date.strip().lower() in ("last week", "pichle hafte", "pichhle hafte", "this week") else end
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
        return turn.note(f"HIS could not run this report: {refused.message}")
    columns, rows, total = report["columns"], report["rows"], report["total"]
    head = f"{report['title']}: {total} matching rows"
    if report.get("sum") is not None:
        head += f", total {sum_field} = {report['sum']}"
    if not total:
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
