"""Keyword (BM25) search over reviewed markdown in knowledge/, with the staff's own words mapped to the pages'."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.core.settings import ROOT


@dataclass(frozen=True)
class Section:
    source: str
    title: str
    body: str


# words that say nothing about the subject, in English, Hinglish and Hindi
_FILLER = set(
    "a an the to of in on for is are do does i my how what why where which can be and or it this with me mein "  # noqa: SIM905
    "ka ki ke ko se par hai hain ho kare karein karu karna kaise kya kyun kyon raha rahi rahe kahan nahi aur ya wala wale karo "
    "कैसे करें करे क्या क्यों कहाँ का की के को से में पर है हैं नहीं और".split()
)

# what staff say -> the words the help pages use
_SAME = {
    "naya": "new add", "nayi": "new add", "नया": "new add", "नई": "new add", "jode": "add", "जोड़ें": "add",
    "banaye": "add create", "बनाएं": "add create", "banwaye": "create", "badle": "edit change", "बदलें": "edit",
    "dhundhe": "search find", "dekhe": "see list", "dikh": "showing", "dikhta": "showing", "dikhti": "showing", "band": "inactive", "delete": "inactive deleted",
    "maal": "stock goods", "receive": "receiving", "received": "receiving", "receipt": "receiving", "रिसीविंग": "receiving", "स्टॉक": "stock",
    "marij": "patient", "मरीज़": "patient", "मरीज": "patient", "पेशेंट": "patient", "purana": "old existing",
    "bharti": "admit admission", "भर्ती": "admit admission", "admit": "admit admission", "admitted": "ipd admission",
    "register": "register registration", "रजिस्टर": "register registration",
    "बिल": "bill billing", "bill": "bill billing", "outpatient": "opd", "ओपीडी": "opd", "आईपीडी": "ipd",
    "अपॉइंटमेंट": "appointment", "रिपोर्ट": "report", "मैसेज": "message chat", "स्टाफ": "staff",
    "वेंडर": "vendor", "supplier": "vendor", "निर्माता": "manufacturer", "company": "manufacturer",
    "रैक": "rack", "खरीद": "purchase", "आदेश": "order", "po": "purchase order", "indent": "purchase request", "demand": "purchase request", "grn": "grn receiving stock",
}


def _words(text: str) -> list[str]:
    found: list[str] = []
    # \w alone splits Hindi words at their vowel signs
    text = re.sub(r"goods (receipt|received) note", "grn", text.lower())
    for word in re.findall(r"[\w\u0900-\u097F]+", text):
        if word not in _FILLER:
            found += _SAME.get(word, word).split()
    return found


# a page's own name counts extra, so the source shown under an answer is the screen that was asked about
NAME_WEIGHT = 3
ASSISTANT_WEIGHT = 0.7


@lru_cache
def sections(folder: Path = ROOT / "knowledge") -> tuple[Section, ...]:
    found = []
    for path in sorted(folder.glob("*.md")):
        for block in re.split(r"(?m)^## ", path.read_text(encoding="utf-8"))[1:]:
            title, _, body = block.partition("\n")
            found.append(Section(path.name, title.strip(), body.strip()))
    return tuple(found)


def search(query: str, limit: int = 3) -> list[Section]:
    docs = [(s, Counter(_words(f"{(s.source[:-3].replace('_', ' ') + ' ') * NAME_WEIGHT}{s.title} {s.title} {s.body}"))) for s in sections()]
    if not docs:
        return []
    average = sum(sum(c.values()) for _, c in docs) / len(docs)
    asked = set(_words(query))
    # it must name something a heading is about; one shared everyday word ("match") is not a question for us
    headings = {w for s, _ in docs for w in _words(f"{s.source[:-3].replace('_', ' ')} {s.title}")}
    if not asked & headings:
        return []
    asked = set(_words(query))
    scores = []
    for index, (section, counts) in enumerate(docs):
        score = 0.0
        for word in asked:
            if not counts[word]:
                continue
            holding = sum(1 for _, c in docs if word in c)
            idf = math.log(1 + (len(docs) - holding + 0.5) / (holding + 0.5))
            tf = counts[word]
            score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * sum(counts.values()) / average))
        # "how do I do X" is about X's screen; the page about the assistant leads only when it is asked about
        if section.source == "assistant.md" and not asked & {"assistant", "ai", "chat"}:
            score *= ASSISTANT_WEIGHT
        if score > 0:
            scores.append((score, index, section))
    return [s for _, _, s in sorted(scores, reverse=True)[:limit]]
