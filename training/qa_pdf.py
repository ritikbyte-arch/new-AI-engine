"""A question-and-answer document from the conversations Claude ran, for staff training and for review.

uv run python -m training.qa_pdf --src .data/training/full.jsonl .data/training/patient.jsonl --out .data/training/HIS_Assistant_QA.pdf
It writes an HTML file and prints it to PDF with Edge or Chrome, which shape Hindi text correctly.
"""

import argparse
import html
import json
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

SECTIONS = [
    ("Vendors", ("search_vendor", "list_vendors", "new_vendor", "change_vendor")),
    ("Manufacturers and racks", ("search_manufacturer", "list_manufacturers", "new_manufacturer", "change_manufacturer",
                                 "search_rack", "list_racks", "new_rack", "change_rack")),
    ("Purchase orders, requests and goods receipt", ("draft_purchase_order", "draft_purchase_request", "draft_stock_receiving")),
    ("OPD billing, admission and discharge", ("draft_opd_bill", "draft_admission", "draft_discharge", "draft_ipd_services")),
    ("Reports and stock", ("run_report",)),
    ("How do I ...? (help from the reviewed manuals)", ("search_help",)),
    ("Filling a form and cancelling", ("set_fields", "cancel_task", "resume_draft", "request_save")),
    ("What the assistant will not do", ("decline", "mark_not_integrated")),
]
CSS = """body{font-family:'Segoe UI','Nirmala UI',Arial,sans-serif;font-size:10.5pt;color:#1b1f23;margin:0}
h1{font-size:20pt;margin:0 0 4pt}h2{font-size:14pt;border-bottom:2px solid #2b6cb0;padding-bottom:3pt;margin-top:20pt;
page-break-after:avoid}.note{color:#555;font-size:9.5pt}.qa{margin:8pt 0;padding:7pt 9pt;border:1px solid #d5dbe3;
border-radius:6px;page-break-inside:avoid}.q{font-weight:600;color:#1a365d}.a{margin-top:3pt}.meta{color:#667;font-size:8.5pt;margin-top:3pt}
.tag{background:#eef3fa;border-radius:3px;padding:0 4px;margin-right:4px}.bad{background:#fdecea}.ok{background:#e8f5e9}"""


def paragraph(text: str) -> str:
    safe = html.escape(text)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    return safe.replace("\n", "<br>")


def entry(row: dict[str, Any]) -> str:
    asked = "<br>".join("Q: " + html.escape(t) for t in row["turns"])
    reply = row["replies"][-1]
    cards = ", ".join(f"{c['type'].replace('_', ' ')}" + (f" “{html.escape(c['title'])}”" if c["title"] else "")
                      + (f" ({c['rows']} rows)" if c["rows"] else "") for c in reply["components"])
    tags = [f"<span class='tag'>{html.escape(t)}</span>" for t in dict.fromkeys(row["tools"])] or ["<span class='tag'>no tool</span>"]
    if row["patient"]:
        tags.append("<span class='tag ok'>patient reports approved</span>" if row["approved"]
                    else "<span class='tag bad'>patient reports not approved</span>")
    meta = " ".join(tags) + (f" shows: {cards}" if cards else "")
    return f"<div class='qa'><div class='q'>{asked}</div><div class='a'>{paragraph(reply['text'])}</div><div class='meta'>{meta}</div></div>"


def build(rows: list[dict[str, Any]], per_seed: int) -> str:
    by_seed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_seed[row["seed"]].append(row)
    sections: dict[str, list[str]] = defaultdict(list)
    for seed, group in sorted(by_seed.items()):
        # one in each language style first, so the document shows English, Hindi and Hinglish
        group.sort(key=lambda r: (r["style"] != "original", r["style"]))
        unique: dict[str, dict[str, Any]] = {}
        for row in group:  # a rewrite that came back unchanged adds nothing to read
            unique.setdefault(" ".join(row["turns"]).strip().lower(), row)
        chosen = list(unique.values())[:per_seed]
        first = chosen[0]
        name = next((n for n, tools in SECTIONS if first["tools"] and first["tools"][0] in tools), None)
        if first["patient"]:
            name = "Patient reports: approved and not approved"
        for row in chosen:
            sections[name or "Other"].append(entry(row))
    order = [n for n, _ in SECTIONS]
    order.insert(5, "Patient reports: approved and not approved")
    body = "".join(f"<h2>{html.escape(n)}</h2>{''.join(sections[n])}" for n in order if sections.get(n))
    total = sum(len(v) for v in sections.values())
    return (f"<!doctype html><meta charset='utf-8'><style>{CSS}</style><h1>HIS Assistant: questions and answers</h1>"
            f"<p class='note'>{total} examples. Every question was typed to the assistant and every answer was produced "
            "by Claude working through the real assistant (its rules, its tools) on a made-up hospital: all names, "
            "numbers and records are invented. Answers are checked automatically: a save is never claimed, a "
            "patient report is shown only when the hospital has approved it, and nothing is guessed.</p>" + body)


def find_browser() -> str | None:
    for name in ("msedge", "chrome"):
        if found := shutil.which(name):
            return found
    for path in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                 r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                 r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if Path(path).exists():
            return path
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-seed", type=int, default=2)
    args = parser.parse_args()
    rows = [json.loads(line) for src in args.src for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    page = args.out.with_suffix(".html")
    page.write_text(build(rows, args.per_seed), encoding="utf-8")
    browser = find_browser()
    if not browser:
        print(f"No Edge or Chrome found; open {page} and print it to PDF.")
        return
    # a private profile, or an Edge that is already open takes the request and prints nothing
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={profile}",
                        f"--print-to-pdf={args.out.resolve()}", page.resolve().as_uri()], check=True, timeout=240)
    print(f"{args.out} ({args.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
