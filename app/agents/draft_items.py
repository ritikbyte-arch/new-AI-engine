"""What stays on a purchase order or request that is already on the screen when the user changes part of it.

The draft tools ask the model for the full list. A small model sends only what the user just said, and the rest of the
order was lost with its vendor. So the list is put together here, from the draft and the user's own words.
"""

import re
from typing import NamedTuple

LIMIT = 30  # AiPurchaseDraft.cs: the most items HIS takes in one draft


class Asked(NamedTuple):
    name: str
    quantity: int  # 0 when the user gave none


class Merged(NamedTuple):
    items: list[Asked]
    problems: list[str]


_THING = r"(?:p\.?o\.?|purchase|orders?|requests?|requisition|indent|demand|pr)"
_NEW = re.compile(
    rf"\b(?:nay[aei]|new|another|fresh|separate|alag|doosr[aei]|dusr[aei]|ek aur)\s+(?:se\s+)?(?:\w+\s+)?{_THING}\b"
    r"|(?:नय[ाेी]|दूसर[ाेी]|अलग)\s+(?:\S+\s+)?(?:PO|पीओ|ऑर्डर|परचेज़?|रिक्वेस्ट)",
    re.IGNORECASE,
)
# "isme", "is order ko", "order mein", "to the PO", "PO ka vendor": the one on the screen is meant
_POINTS = re.compile(
    rf"\b(?:is|us)(?:me|mein|main|mai|mei|ko|ka|ki|ke|se)\b|\b(?:isi|usi|is|us|this|that|same|current)\s+{_THING}\b"
    rf"|\b{_THING}\s+(?:me|mein|main|mai|mei|se)\b|\b(?:to|in|on|from|of)\s+(?:the|my|this|that)\s+(?:purchase\s+)?{_THING}\b"
    rf"|\b{_THING}\s+k[aei]\s+(?:vendor|supplier|department|quantity|qty)\b"
    r"|(?:इस|उस)(?:में|को|का|की|के|से)|(?:PO|पीओ|ऑर्डर|रिक्वेस्ट)\s+(?:में|से)",
    re.IGNORECASE,
)
_REMOVE = re.compile(
    r"\b(?:remove|delete|drop|hata\w*|nikaa?l\w*|take (?:out|off)|nahin? chahiye|don'?t (?:need|want)|not needed)\b"
    r"|हटा|निकाल|डिलीट|रिमूव|नहीं चाहिए",
    re.IGNORECASE,
)
_CHANGE = re.compile(r"\b(?:change|badal\w*|instead|replace|update|(?:ki|ke) (?:jagah|badle))\b|बदल|की जगह", re.IGNORECASE)
_ADD = re.compile(r"\b(?:add|include|jod\w*|bhi|also|too|as well)\b|जोड़|भी|ऐड", re.IGNORECASE)
_CREATE = re.compile(r"\b(?:bana\w*|banwa\w*|create|make|raise|prepare|draft)\b|बना", re.IGNORECASE)
_BUY = re.compile(rf"\b(?:{_THING}|manga\w*|mangwa\w*|chahiye|need|buy)\b|ऑर्डर|मंगवा|चाहिए|रिक्वेस्ट|पीओ", re.IGNORECASE)


_NEVER = re.compile(r"(?:\b(?:mat|na|nahi|don'?t|do not|never)\b|मत|नहीं)\s*(?:\w+\s+)?$", re.IGNORECASE)
_CLAUSE = re.compile(r"[,;।\n]|\b(?:aur|and|phir|then)\b|और|फिर", re.IGNORECASE)
_LEADS = re.compile(r"^\s*(?:please\s+)?(?:remove|delete|drop|add|include|take)\b", re.IGNORECASE)
# "X ki jagah Y" swaps the item; "20 ki jagah 30" is its quantity
_SWAPPED = (
    re.compile(r"(?P<old>[^,;।\n]*?)\s(?:(?:ki|ke) (?:jagah|badle)|की जगह)(?!\s*\d)", re.IGNORECASE),
    re.compile(r"\b(?:instead of|replace)\s+(?!\d)(?P<old>.+?)(?=\s+(?:with|by)\b|[,;।\n]|$)", re.IGNORECASE),
)
_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def starts_new(message: str) -> bool:
    """True when the sentence asks for another order, not for a change to the one on the screen."""
    if _NEW.search(message):
        return True
    if _POINTS.search(message) or _REMOVE.search(message) or _CHANGE.search(message):
        return False
    if not _BUY.search(message):
        return False  # "30 pack karo", or the answer to "which one?" and "how many?"
    return bool(_CREATE.search(message)) or not _ADD.search(message)


def merge(message: str, lines: list[str], asked: list[Asked]) -> Merged:
    """The full list for the draft in `lines` ("NAME x QTY") after what the user said and the model understood."""
    earlier = [Asked(name, int(qty)) for name, _, qty in (line.rpartition(" x ") for line in lines)]
    names = [i.name for i in earlier]
    adding = bool(_ADD.search(message))
    # "Dolo 30 karo" means the Dolo on the order; "Dolo bhi add karo" may be another strength, so HIS decides
    known = [i._replace(name=_on_order(i.name, names, exact=adding)) for i in asked]
    packs = {i.name: i.quantity for i in earlier}

    gone, problems = _removed(message, earlier)
    after = message[found.end() :] if (found := _REMOVE.search(message)) else message
    if problems:
        return Merged([], problems)
    if not gone and _removing(message):  # a spelling code can't match: the model knew what was meant
        gone = [i.name for i in known if i.name in packs and not i.quantity]
        if not gone and known:
            return Merged([i if i.quantity else i._replace(quantity=packs.get(i.name, 0)) for i in known], [])
    if any(i.name not in packs for i in known):
        gone += [name for pattern in _SWAPPED for found in pattern.finditer(message)
                 for name in _named(found["old"], earlier)]
    for item in known:
        # "20 hata kar 30 karo": the new number is the user's own, not one the model made up
        changed = item.quantity != packs.get(item.name) and re.search(rf"\b{item.quantity}\b", after)
        if item.name in gone and not changed or item.name in packs and not item.quantity:
            continue  # the item to remove, or one named again without a number
        packs[item.name] = item.quantity
        gone = [name for name in gone if name != item.name]
    return Merged([Asked(name, qty) for name, qty in packs.items() if name not in gone], [])


def _words(text: str) -> list[str]:
    return [w.upper() for w in _WORD.findall(text)]


def _on_order(asked: str, names: list[str], exact: bool) -> str:
    """The order's own spelling of an item, when only one item on it can be meant."""
    same = [n for n in names if _words(n) == _words(asked)]
    if not same and not exact and _words(asked):
        same = [n for n in names if all(w in n.upper() for w in _words(asked))]
    return same[0] if len(same) == 1 else asked


def _named(text: str, earlier: list[Asked]) -> list[str]:
    """The items on the order that this text names by their first word, and by strength when it gives one."""
    words = _words(text)
    found = []
    for name, packs in earlier:
        first, *rest = _words(name)
        if first not in words:
            continue
        after = words[words.index(first) + 1 :][:1]
        if after and after[0][0].isdigit() and after[0] != str(packs) and not any(w.startswith(after[0]) for w in rest):
            continue  # "Dolo 1000" is not DOLO 650MG TAB
        found.append(name)
    return found


def _removing(message: str) -> bool:
    return any(_takes_out(clause) for clause in _CLAUSE.split(message))


def _takes_out(clause: str) -> bool:
    found = _REMOVE.search(clause)
    return found is not None and not _NEVER.search(clause[: found.start()])


def _removed(message: str, earlier: list[Asked]) -> tuple[list[str], list[str]]:
    """The items the user wants off the order, and a question when a name fits several of them."""
    clauses = [c for c in _CLAUSE.split(message) if c.strip()]
    verb_first = bool(clauses and _LEADS.search(clauses[0]))  # "remove A and B", but "A aur B hata do"
    groups: list[str] = []
    waiting = ""
    for clause in clauses:
        acts = any(p.search(clause) for p in (_REMOVE, _ADD, _CHANGE)) or bool(re.search(r"\d+\s*\w*\s*kar", clause))
        if acts:
            groups.append(f"{waiting} {clause}")
            waiting = ""
        elif verb_first and groups:
            groups[-1] += f" {clause}"
        else:
            waiting += f" {clause}"
    gone, problems = [], []
    for group in filter(_takes_out, groups):
        said = _named(group, earlier)
        firsts = {_words(n)[0] for n in said}
        for first in sorted(firsts):
            same = [n for n in said if _words(n)[0] == first]
            if len(same) > 1:
                spoken = next(w for w in _WORD.findall(group) if w.upper() == first)
                problems.append(f'Which item is "{spoken}"? {", ".join(same)}')
            gone += same
    return gone, problems
