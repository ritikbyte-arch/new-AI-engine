"""Which tools a small local model needs for this question.

Every tool's description is text the model must read before answering; on a modest computer all of them take
most of the time and confuse a small model. An unclear question keeps every tool: guessing wrong would take
away the one that was needed. Cloud models always get every tool.
"""

import re

from app.forms.module import modules
from app.orchestration.state import State

# offered whatever the topic is; they do not count as knowing the topic
ALWAYS = {"decline", "mark_not_integrated", "search_help", "request_save", "cancel_task", "resume_draft", "open_screen"}

_WORDS: list[tuple[str, tuple[str, ...]]] = [
    (r"vendor|supplier|वेंडर|सप्लायर", ("vendor",)),
    # only a vendor has these: "Aravali Medicals ke credit days 20 kar do" does not say the word vendor
    (r"\bcredit\s*(?:days?|din|limit)\b|\bgstin\b|क्रेडिट", ("vendor",)),
    (r"manufactur|\bmfg\b|निर्माता|कंपनी|मैन्यु?ू?फैक्चर|मैन्यूफै", ("manufacturer",)),
    (r"purchase order|\bpo\b|\border|ऑर्डर", ("draft_purchase_order", "run_report")),
    (r"request|demand|indent|डिमांड|रिक्वेस्ट", ("draft_purchase_request", "run_report")),
    (r"\bgrn\b|receiv|\baaya\b|\baaye\b|invoice|challan|deliver|bhej diye|\bentry\b|रिसीव", ("draft_stock_receiving", "run_report")),
    # a test or service name alone ("CBC add karo") means a bill, not the form of the screen it was typed on
    (r"\bbill|बिल|\bcbc\b|x-?\s?ray|\becg\b|\bscan\b|\bconsult|सीबीसी", ("draft_opd_bill", "draft_ipd_services", "run_report")),
    (r"admit|admission|\bbh?arti\b|भर्ती", ("draft_admission", "run_report")),
    (r"discharge|डिस्चार्ज", ("draft_discharge", "run_report")),
    (r"\brack|रैक|\blocation\b|लोकेशन|cold room", ("rack",)),
    # the Item Master form only: a stock question about an item is a report
    (r"item\s*master|medicine\s*master|(?:naya|naye|nayi|nya|nai|new|add)\s+(?:ite?ms?|itam|itme|medicine|dawa\w*|dawai)|(?:ite?m|itam|medicine)\s+add\b"
     + r"|आइटम\s*मास्टर|दवा\s*मास्टर|(?:नया|नई|नयी)\s+(?:आइटम|दवा|दवाई|मेडिसिन)|(?:आइटम|दवा|मेडिसिन)\s+जोड़", ("item",)),
    # stock levels are a report even when the vendor screen is open ("reorder level se kam wale items")
    (r"re-?order|low stock|out of stock|stock\s*(?:se\s*)?kam|\bkam\s+stock|khatam|shortage|नीचे|कम स्टॉक", ("run_report",)),
    (r"\bwise\b|के हिसाब से|\bhis+a+b\s+se\b|\bfor each\b|\b(?:split|group)\b.*\bby\b|\btotal\b|\bamount\b|टोटल|अमाउंट|\bitems?\b.*\brack\b|\brack\b.*\bitems?\b|रैक.*आइटम", ("run_report",)),
    (r"report|kitne|kitna|\bcount|stock|\bbed|patient|\blab\b|\bsale|\btest|कितने|रिपोर्ट|स्टॉक|बेड|मरीज|\bstok\b",
     ("run_report",)),
]


_SUPPLIER_BILL = re.compile(r"\binv[-\s]?\w*\d|\bbatch\b|\bexpiry\b|\bmrp\b|\bchallan\b|\binvoice\b", re.IGNORECASE)


_TYPED_RECEIVE = re.compile(r"\bre?cie?ve|\brecv|\baa?ya\b|\baa?ye\b|\bgrn\b", re.IGNORECASE)


_ORDERING = re.compile(
    r"\bmangw\w*|\bmangv\w*|\bmanga\w*|\border\s+(?:dena|do|karna|karni)\b"
    r"|मंगव\w*|मंगा\w*|मँगव\w*"  # Hindi "mangwana"
    r"|\bneed\s+\d+\s+(?:packs?|strips?|boxes)\b|\border\s+\S+(?:\s+\S+)?\s+\d+\s+(?:packs?|strips?|boxes)\b",  # plain English
    re.IGNORECASE)
# "pharmacy mein kya mangwana padega" asks which items run short; "vendor wise amount" asks for a grouped report
_WHAT_TO_ORDER = re.compile(r"\bkya\b|\bwhat\b|\bk(?:au|o)n\b|क्या|कौन", re.IGNORECASE)
_NEW_VENDOR = re.compile(r"(?:\bnaya|\bnaye|\bnayi|\bnew)\s+(?:vendor|supplier)|vendor\s+add", re.IGNORECASE)


# "Cipla ka short code kya hai": a question about one record's detail, never a form to fill
_DETAIL_FIELD = re.compile(r"short\s*code|\bgst\w*|credit|licen[cs]e|\bemail\b|\bphone\b|contact\s+number|\baddress\b", re.IGNORECASE)
_ASKING = re.compile(r"\bkya\b|\bkitn\w*|\bkaun\w*|\bbata\w*|\bwhat\b|\bwhich\b|\bdikha\w*|\?", re.IGNORECASE)
_CHANGING = re.compile(r"kar\s*do|\bkaro\b|\bkarna\b|\bkarni\b|badal\w*|\bchange\b|\bset\b|\bupdate\b|\brakh\w*|\bdaal\w*|\badd\b", re.IGNORECASE)


def needed(message: str, route: str, state: State) -> set[str] | None:
    """Tool names or module keys for this turn, or None for every tool."""
    topics = {topic for pattern, found in _WORDS if re.search(pattern, message, re.IGNORECASE) for topic in found}
    if _SUPPLIER_BILL.search(message) or _TYPED_RECEIVE.search(message):  # typos ("recieve", "aya") must not hide it
        topics |= {"draft_stock_receiving", "run_report"}
    if _ORDERING.search(message) and not _NEW_VENDOR.search(message):
        topics -= {"vendor"}  # "supplier se mangwana hai" is an order, not a vendor form
        topics |= {"draft_purchase_order", "draft_purchase_request"}
        if _WHAT_TO_ORDER.search(message):
            topics.add("run_report")
    if "draft_stock_receiving" in topics and _SUPPLIER_BILL.search(message):
        topics -= {"draft_opd_bill", "draft_ipd_services"}  # a supplier's bill is stock coming in, not a patient's bill
    lookup = bool(_DETAIL_FIELD.search(message) and _ASKING.search(message) and not _CHANGING.search(message))
    if lookup:
        topics |= {"vendor", "manufacturer"}
    screen = route.split("/")[0]
    named = bool(topics)  # the words already say what this is about
    if not named:
        topics |= {key for key, module in modules().items() if screen and screen == module.screen.strip("/")}
    # a short follow-up ("45 kar do") belongs to the open form; a whole sentence about something else does not
    if state.draft and not lookup and (not named or len(message.split()) <= 4):
        topics |= {state.draft.module, "set_fields"}
    if state.selected and not named:
        topics.add(state.selected.module)
    for on_screen, tool in (
        (state.order, "draft_purchase_order"),
        (state.requisition, "draft_purchase_request"),
        (state.receipt, "draft_stock_receiving"),
        (state.bill, "draft_opd_bill"),
    ):
        if on_screen:
            topics.add(tool)
    return topics or None


def wanted(tool: str, topics: set[str]) -> bool:
    if tool in ALWAYS or tool in topics:
        return True
    # module tools carry the module's name: list_vendors, change_rack, open_manufacturer_screen
    parts = tool.split("_")
    return any(key in parts or f"{key}s" in parts for key in topics if key in modules())
