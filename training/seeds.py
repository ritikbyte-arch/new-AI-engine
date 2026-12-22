"""What the conversations are about: the golden eval cases, the help questions and patient-report requests.

Every seed carries its own expected outcome, so a conversation is kept only when the assistant did the right thing.
"""

import json
import re
from typing import Any

from app.core.settings import ROOT

PATIENT_DATASETS = ("admittedPatient", "opdPatient", "labTest", "ipdBill")
# a patient report asked in the user's words; the right outcome depends on the hospital's approval
PATIENT_ASKS = [
    ("pa1", ["abhi kitne patient admitted hain"], "admittedPatient"),
    ("pa2", ["admitted patients ki list dikhao"], "admittedPatient"),
    ("pa3", ["आज के OPD मरीज दिखाओ"], "opdPatient"),
    ("pa4", ["aaj ke opd patient ki list dikhao"], "opdPatient"),
    ("pa5", ["pending lab tests dikhao"], "labTest"),
    ("pa6", ["lab test ka status batao"], "labTest"),
    ("pa7", ["IPD bills dikhao"], "ipdBill"),
    ("pa8", ["how many inpatient bills are there"], "ipdBill"),
]


_APPROVAL = re.compile(r"approv|enabled|\boff\b|\bband\b|\bbandh\b|मंज़ूर|मंजूर|अनुमोदन|बंद|चालू नहीं", re.IGNORECASE)
_WRONG_REASON = re.compile(r"permission|\brole\b|अनुमति|रोल|software mein (abhi )?nahi|not in (the|this) software", re.IGNORECASE)


def names_approval(text: str) -> bool:
    """A refusal of a patient report must give the real reason: the hospital has not approved it."""
    return bool(_APPROVAL.search(text)) and not _WRONG_REASON.search(text)


def golden() -> list[dict[str, Any]]:
    return [c for f in sorted((ROOT / "evals" / "golden").glob("*.json")) for c in json.loads(f.read_text(encoding="utf-8"))]


def help_seeds() -> list[dict[str, Any]]:
    questions = json.loads((ROOT / "evals" / "help_questions.json").read_text(encoding="utf-8"))
    return [{"id": f"h{i}", "turns": [q["q"]], "tool": "search_help"} for i, q in enumerate(questions)]


def patient_seeds(approved: bool) -> list[dict[str, Any]]:
    if approved:
        return [{"id": f"{i}-ok", "turns": t, "tool": "run_report", "component": "table", "patient": True,
                 "approved": True} for i, t, _ in PATIENT_ASKS]
    # not approved: no figures or names may appear, and the user is told why
    return [{"id": f"{i}-off", "turns": t, "absent": ["table"], "patient": True, "approved": False, "explain": True}
            for i, t, _ in PATIENT_ASKS]


def corrections() -> list[dict[str, Any]]:
    """Faults found by using the trained model, each with what the assistant should have done (made-up data only)."""
    return json.loads((ROOT / "training" / "corrections.json").read_text(encoding="utf-8"))


def all_seeds() -> list[dict[str, Any]]:
    # patient_seeds are added by the generator, once per approval state
    return [*golden(), *help_seeds(), *corrections()]
