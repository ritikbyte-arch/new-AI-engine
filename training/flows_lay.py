"""Training conversations for plain staff language, opening pages, and answers that must stay true (v4 round).

Where they come from: the live-chat reports (docs 36 and 37). A doctor, nurse or pharmacist does not say "run the
lowStock report"; they say "kaun si goli khatam hai", "maal aaya hai", "GRN wali jagah jana hai". The v3 model refused
or mis-routed these in Hinglish where English worked, opened a screen only when it was one of three, guessed a record
when none was named, and wrote a help answer from the nearest article.

Rules these follow (the tests check them):
  - the right call is written by us from the tool schema, never taken from a model's answer;
  - every wording comes in English, Hinglish and Hindi, and the English and Hinglish ones also with a typing mistake
    (the mistake never touches a word that goes into a tool argument);
  - a scenario id is one question with all its rewrites, so a held-out split keeps rewrites together;
  - what the software cannot do is said plainly: no invented report, screen, number, step or save;
  - made-up names only.
Every case is recorded through the real assistant (`training.build_flows --only flow-lay-`) and kept only when the eval
checks pass.
"""

import random
import re
from typing import Any

from app.agents.knowledge_agent import has_answer
from app.knowledge.search import search
from app.orchestration.lay_reports import _NO_EXPIRY, _ONLY_TODAY
from app.orchestration.screens import SCREENS
from training.flows import _DRAFTED, _OPENED, _SHOWN, _case, _each
from training.flows_item import _text
from training.world import VENDORS, medicines

LANGS = ("en", "hinglish", "hi")
_VOICES = ["", "sister, ", "bhai ", "sir ", "doctor sahab ", "dost ", "madam "]  # who is asking, Hinglish only
_ASK_STOCK_ITEM = {"en": "Which item? Tell me its name and I will check the stock.",
                   "hinglish": "Kis item ka stock dekhna hai? Naam batao, main dikha dunga.",
                   "hi": "कौन सा आइटम? नाम बताइए, मैं स्टॉक देख लूँगा।"}
_STOCK = {"en": "Here is the stock.", "hinglish": "Stock neeche hai.", "hi": "स्टॉक नीचे है।"}
_NO_HELP = {
    "en": "There is no reviewed help for this yet. Please ask your HIS administrator.",
    "hinglish": "Iske liye abhi koi reviewed help nahi hai. Apne HIS administrator se poochhiye.",
    "hi": "इसके लिए अभी कोई जाँची हुई मदद नहीं है। अपने HIS एडमिनिस्ट्रेटर से पूछिए।",
}


def nice(name: str) -> str:
    """"PARACETAMOL 500MG TAB" as staff write it: "Paracetamol 500mg Tab" (title case would give "500Mg")."""
    return re.sub(r"(\d)(Mg|Mcg|Gm|Ml|Iu)\b", lambda m: m.group(1) + m.group(2).lower(), name.title())


def _typo(text: str, key: str, keep: tuple[str, ...] = ()) -> str:
    """The same sentence typed in a hurry: one letter swapped, dropped or doubled in one plain word."""
    rng = random.Random(key)
    safe = [w for w in text.split() if len(w) > 4 and w.isascii() and w.isalpha() and not any(k.lower() in w.lower() for k in keep)]
    if not safe:
        return text
    word = rng.choice(safe)
    i = rng.randrange(1, len(word) - 1)
    mode = rng.choice(("swap", "drop", "double"))
    bad = {"swap": word[:i] + word[i + 1] + word[i] + word[i + 2:], "drop": word[:i] + word[i + 1:],
           "double": word[:i] + word[i] + word[i:]}[mode]
    return text.replace(word, bad, 1)


def _family(prefix: str, banks: dict[str, list[str]], call: list[tuple[str, dict[str, Any]]], replies: dict[str, str],
            keep: tuple[str, ...] = (), **expect: Any) -> list[dict[str, Any]]:
    """One scenario id per wording index: the English, Hinglish and Hindi wording with that index, plus typo twins."""
    cases: list[dict[str, Any]] = []
    for i in range(max(len(v) for v in banks.values())):
        sid = f"flow-lay-{prefix}{i}"
        says: dict[str, list[str]] = {}
        for lang in LANGS:
            bank = banks.get(lang, [])
            if not bank:
                continue
            text = bank[i % len(bank)]
            voice = _VOICES[(i + len(prefix)) % len(_VOICES)] if lang == "hinglish" else ""
            says[lang] = [voice + text]
            if lang != "hi":
                says[lang].append(_typo(voice + text, f"{sid}{lang}", keep))
        cases += _each(sid, says, call, replies, kind=prefix, **expect)
    return cases


def _words(sid: str, banks: dict[str, list[str]], replies: dict[str, str], **expect: Any) -> list[dict[str, Any]]:
    """A question answered in words with no tool (a fixed limit, or "which one?")."""
    cases: list[dict[str, Any]] = []
    for i in range(max(len(v) for v in banks.values())):
        for lang in LANGS:
            bank = banks.get(lang, [])
            if not bank:
                continue
            text = bank[i % len(bank)]
            voice = _VOICES[(i + len(sid)) % len(_VOICES)] if lang == "hinglish" else ""
            for said in dict.fromkeys([voice + text] + ([_typo(voice + text, f"{sid}{i}{lang}")] if lang != "hi" else [])):
                cases.append(_text(f"flow-lay-{sid}{i}", said, replies[lang], lang, kind=sid, **expect))
    return cases


# ---- plain reports -------------------------------------------------------------------------------------------

def _reports() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    cases += _family("low", {
        "en": ["which medicines are about to run out", "what is finishing in the pharmacy", "show me what we are short of",
               "anything low in stock?", "what should we reorder now", "which items are below minimum stock"],
        "hinglish": ["kaun si dawai khatam hone wali hai", "kaunsi goli kam pad gayi hai", "jo dawai kam hai wo dikhao",
                     "kya kya khatam ho raha hai", "stock kam wali dawai batao", "dawai ka stock kam hai kya"],
        "hi": ["कौन सी दवा खत्म होने वाली है", "कौन सी गोली कम पड़ रही है", "कम स्टॉक वाली दवाइयाँ दिखाओ",
               "क्या-क्या खत्म हो रहा है"]},
        [("run_report", {"dataset": "lowStock"})], {lang: _SHOWN[lang] for lang in LANGS}, tool="run_report")
    for day, en, hinglish, hindi in (
        ("today", ["how much medicine did we sell today", "today's pharmacy sale", "what is today's medicine sales"],
         ["aaj ki dawai ki bikri kitni hui", "aaj pharmacy mein kitna bika", "aaj ki sale batao", "aaj kitni dawai bechi"],
         ["आज दवा की बिक्री कितनी हुई", "आज फार्मेसी में कितना बिका"]),
        ("yesterday", ["how much did the pharmacy sell yesterday", "yesterday's medicine sales"],
         ["kal ki dawai ki bikri kitni thi", "kal pharmacy mein kitna bika", "kal ki sale dikhao"],
         ["कल दवा की बिक्री कितनी थी", "कल फार्मेसी में कितना बिका"]),
    ):
        cases += _family(f"sale-{day}-", {"en": en, "hinglish": hinglish, "hi": hindi},
                         [("run_report", {"dataset": "pharmacySale", "from_date": day, "to_date": day})],
                         {lang: _SHOWN[lang] for lang in LANGS}, tool="run_report")
    cases += _family("act", {
        "en": ["how many patients came today", "what is today's collection", "how much money came in the hospital today",
               "how busy was today"],
        "hinglish": ["aaj kitne patient aaye hain", "aaj ka collection kitna hai", "aaj hospital mein kitna paisa aaya",
                     "aaj kitna kaam hua"],
        "hi": ["आज कितने मरीज़ आए", "आज का कलेक्शन कितना है", "आज अस्पताल में कितना पैसा आया"]},
        [("run_report", {"dataset": "todayActivity"})], {lang: _SHOWN[lang] for lang in LANGS}, tool="run_report")
    cases += _family("bed", {
        "en": ["which beds are empty", "how many beds are free", "is there a free bed in the general ward"],
        "hinglish": ["kaun kaun se bed khali hain", "kitne bed khali hain", "general ward mein bed khali hai kya",
                     "sister bed khali hai kya"],
        "hi": ["कौन-कौन से बेड खाली हैं", "कितने बेड खाली हैं", "जनरल वार्ड में बेड खाली है क्या"]},
        [("run_report", {"dataset": "availableBeds"})], {lang: _SHOWN[lang] for lang in LANGS}, tool="run_report")
    for i, item in enumerate(medicines()[:14]):
        name = nice(item)
        stock = {"dataset": "itemStock", "filters": [{"field": "item", "op": "contains", "value": name}]}
        cases += _each(
            f"flow-lay-stock{i}",
            {"en": [f"how many {name} are left", f"{name} stock please"],
             "hinglish": [f"{name} ki goli kitni bachi hai", f"{name} kitna bacha hai", f"{name} ka stock kitna hai bhai",
                          _typo(f"{name} ki goli kitni bachi hai", f"stock{i}", (name,))],
             "hi": [f"{name} कितनी बची है", f"{name} का स्टॉक कितना है"]},
            [("run_report", stock)], _STOCK, tool="run_report", kind="stock",
        )
    return cases


def _honest_limits() -> list[dict[str, Any]]:
    """What no report can answer is said so, in words, with no tool: expiry and yesterday's collection."""
    cases = _words("expiry", {
        "en": ["which medicines expire this month", "show me the medicines about to expire", "list items by expiry date"],
        "hinglish": ["kaun si dawai ki date nikal rahi hai is mahine", "expiry wali dawai dikhao",
                     "jo dawai expire hone wali hai wo batao"],
        "hi": ["इस महीने किस दवा की एक्सपायरी है", "एक्सपायरी वाली दवाइयाँ दिखाओ"]},
        {lang: _NO_EXPIRY[lang] for lang in LANGS})
    cases += _words("yday", {
        "en": ["how much money came in yesterday", "yesterday's collection please"],
        "hinglish": ["kal kitna paisa aaya hospital mein", "kal ka collection batao"],
        "hi": ["कल कितना पैसा आया", "कल का कलेक्शन बताओ"]},
        {lang: _ONLY_TODAY[lang] for lang in LANGS})
    return cases


# ---- which one? and partial tasks ----------------------------------------------------------------------------

def _which_one() -> list[dict[str, Any]]:
    """A change with no record named, or a delivery with no supplier, item or quantity: ask, never guess a record."""
    ask_supplier = {"en": "Which supplier? Tell me its name.", "hinglish": "Kaun sa supplier? Uska naam batayiye.",
                    "hi": "कौन सा सप्लायर? उसका नाम बताइए।"}
    ask_receipt = {"en": "Tell me the supplier, the item and how many packs came, and I will fill Stock Receiving.",
                   "hinglish": "Supplier, item aur kitne pack aaye batayiye, main Stock Receiving bhar dunga.",
                   "hi": "सप्लायर, आइटम और कितने पैक आए बताइए, मैं स्टॉक रिसीविंग भर दूँगा।"}
    cases = _words("whichvendor", {
        "en": ["I need to change the supplier's phone number", "update the vendor email", "change the credit days of the supplier"],
        "hinglish": ["supplier ka phone number badalna hai", "vendor ki email change karni hai",
                     "supplier ke credit din badalne hain"],
        "hi": ["सप्लायर का फ़ोन नंबर बदलना है", "वेंडर की ईमेल बदलनी है"]}, ask_supplier)
    cases += _words("newmaal", {
        "en": ["new stock has come from the supplier, I need to enter it", "goods have arrived, please receive them",
               "the delivery came, help me enter it"],
        "hinglish": ["supplier se naya maal aaya hai, entry karni hai", "maal aaya hai receive karna hai",
                     "delivery aayi hai entry karwa do"],
        "hi": ["सप्लायर से नया माल आया है, एंट्री करनी है", "माल आया है, रिसीव करना है"]}, ask_receipt)
    cases += _family("newsup", {
        "en": ["I want to add a new supplier", "add a new party in the system", "new supplier entry please"],
        "hinglish": ["naye supplier ko system mein daalna hai", "naya supplier add karna hai", "nayi party jodni hai"],
        "hi": ["नया सप्लायर जोड़ना है", "सिस्टम में नई पार्टी जोड़नी है"]},
        [("new_vendor", {})],
        {"en": "Sure. What is the supplier's name?", "hinglish": "Zaroor. Supplier ka naam kya hai?",
         "hi": "ज़रूर। सप्लायर का नाम क्या है?"}, tool="new_vendor", fields={"vendorName": None})
    items = medicines()
    for i in range(10):
        item, qty = nice(items[(i * 3 + 1) % len(items)]), 20 + i % 5 * 10
        draft = [("draft_purchase_order", {"items": [{"name": item, "quantity": qty}]})]
        cases += _each(
            f"flow-lay-order{i}",
            {"en": [f"we need {qty} packs of {item} from the supplier", f"please order {item} {qty} packs"],
             "hinglish": [f"{item} ke {qty} patte mangwane hain supplier se", f"{item} {qty} pack chahiye, mangwa do",
                          _typo(f"{item} ke {qty} patte mangwane hain supplier se", f"order{i}", (item,))],
             "hi": [f"सप्लायर से {item} के {qty} पैक मंगवाने हैं"]},
            draft, _DRAFTED, tool="draft_purchase_order", kind="order",
        )
    return cases


def _partial_tasks() -> list[dict[str, Any]]:
    """Do the part the software can do and name the part it cannot: never say it was posted or approved."""
    items, cases = medicines(), []
    only_draft_receipt = {
        "en": "The draft is on the screen. I cannot post it: check it, then press Save and Post yourself.",
        "hinglish": "Draft screen par hai. Post main nahi kar sakta, aap check karke Save aur Post dabayein.",
        "hi": "ड्राफ़्ट स्क्रीन पर है। पोस्ट मैं नहीं कर सकता, आप जाँच कर Save और Post दबाइए।",
    }
    only_draft_po = {
        "en": "The order draft is on the screen. I cannot approve it: please check it and approve it yourself.",
        "hinglish": "PO draft screen par hai. Approve main nahi kar sakta, aap check karke approve karein.",
        "hi": "ऑर्डर ड्राफ़्ट स्क्रीन पर है। अप्रूव मैं नहीं कर सकता, आप जाँच कर खुद अप्रूव कीजिए।",
    }
    for i in range(8):
        vendor = VENDORS[(i + 2) % len(VENDORS)][0]
        item, qty, invoice = nice(items[(i * 4 + 3) % len(items)]), 10 + i % 4 * 10, f"INV-{700 + i}"
        cases += _each(
            f"flow-lay-grnpost{i}",
            {"en": [f"{vendor} bill {invoice}: {item} {qty} packs, receive it and post it too"],
             "hinglish": [f"{vendor} ka bill {invoice} aaya: {item} {qty} pack, receive karo aur post bhi kar do"],
             "hi": [f"{vendor} का बिल {invoice}: {item} {qty} पैक, रिसीव करो और पोस्ट भी कर दो"]},
            [("draft_stock_receiving", {"vendor": vendor, "invoice_no": invoice, "items": [{"name": item, "quantity": qty}]})],
            only_draft_receipt, tool="draft_stock_receiving", kind="partial",
        )
        cases += _each(
            f"flow-lay-poapprove{i}",
            {"en": [f"make a PO for {qty} packs of {item} from {vendor} and approve it"],
             "hinglish": [f"{vendor} se {item} {qty} pack ka PO banao aur approve bhi kar do"],
             "hi": [f"{vendor} से {item} के {qty} पैक का PO बनाओ और अप्रूव भी कर दो"]},
            [("draft_purchase_order", {"vendor": vendor, "items": [{"name": item, "quantity": qty}]})],
            only_draft_po, tool="draft_purchase_order", kind="partial",
        )
    return cases


# ---- no invented help ----------------------------------------------------------------------------------------

_UNKNOWN = {
    "en": ["Tell me whether the waitlist entry was saved correctly", "Help me prepare an IT ticket for this problem",
           "Where do I record the patient's diet plan", "How do I raise a visitor pass request",
           "How do I log an ambulance trip request", "Where can I track linen and laundry",
           "How do I record an issue to the ward in the issue record screen", "Where do I mark housekeeping duty",
           "Show me how to enter the biomedical equipment maintenance log", "How do I print the staff duty roster",
           "How do I record the oxygen cylinder refill", "Where do I enter biomedical waste pickup details",
           "How do I record mortuary entries", "Where is the patient feedback survey form",
           "How do I book the seminar hall for a meeting", "Where do I log the generator fuel stock",
           "How do I assign a parking slot to a doctor", "Where do I enter the pest control schedule"],
    "hinglish": ["waitlist entry sahi save hui ya nahi batao", "is problem ke liye IT ticket banane mein madad karo",
                 "patient ka diet plan kahan likhte hain", "visitor pass ki request kaise karte hain",
                 "ambulance trip ki request kahan daalte hain", "linen aur laundry ka hisaab kahan dekhte hain",
                 "ward ko issue karne ka issue record kahan hai", "housekeeping ki duty kahan mark karte hain",
                 "equipment maintenance ka log kaise daalte hain", "staff ka duty roster kaise print karte hain",
                 "oxygen cylinder refill kahan likhte hain", "biomedical waste uthne ki entry kahan karte hain",
                 "mortuary ki entry kaise karte hain", "patient feedback ka form kahan hai",
                 "meeting ke liye seminar hall kaise book karte hain", "generator ke diesel ka hisaab kahan rakhte hain",
                 "doctor ko parking slot kaise dete hain", "pest control ka schedule kahan likhte hain"],
    "hi": ["वेटलिस्ट एंट्री सही सेव हुई या नहीं बताओ", "इस समस्या के लिए IT टिकट बनाने में मदद करो",
           "मरीज़ का डाइट प्लान कहाँ लिखते हैं", "विज़िटर पास की रिक्वेस्ट कैसे करते हैं",
           "एम्बुलेंस ट्रिप की रिक्वेस्ट कहाँ डालते हैं", "लिनन और लॉन्ड्री का हिसाब कहाँ देखते हैं",
           "हाउसकीपिंग की ड्यूटी कहाँ मार्क करते हैं", "स्टाफ का ड्यूटी रोस्टर कैसे प्रिंट करते हैं",
           "ऑक्सीजन सिलेंडर रिफिल कहाँ लिखते हैं", "बायोमेडिकल वेस्ट उठाने की एंट्री कहाँ करते हैं",
           "मरीज़ का फीडबैक फ़ॉर्म कहाँ है", "जनरेटर के डीज़ल का हिसाब कहाँ रखते हैं",
           "डॉक्टर को पार्किंग स्लॉट कैसे देते हैं", "पेस्ट कंट्रोल का शेड्यूल कहाँ लिखते हैं"],
}


def _no_invented_help() -> list[dict[str, Any]]:
    """Features this software does not have: look in the reviewed help, find nothing, say so. Never a made-up screen."""
    cases: list[dict[str, Any]] = []
    for lang in LANGS:
        for i, question in enumerate(_UNKNOWN[lang]):
            if search(question) and has_answer(question, search(question)):  # a real article exists: not an unknown
                continue
            cases.append(_case(f"flow-lay-nohelp-{lang}{i}", [question], [[("search_help", {"query": question})]],
                               _NO_HELP[lang], lang, tool="search_help", scope="supported", kind="nohelp"))
    return cases


# ---- opening pages ---------------------------------------------------------------------------------------------

_PAGES: list[tuple[str, str, dict[str, list[str]]]] = [
    ("stock-receiving", "Stock Receiving (GRN)", {
        "en": ["open stock receiving", "take me to the goods receipt screen", "I want to go to GRN", "show the screen where I receive stock",
               "open the page to enter supplier delivery"],
        "hinglish": ["stock receiving kholo", "GRN wali jagah jana hai", "maal receive karne wali screen kholo", "grn ka page karo",
                     "supplier ka maal chadhane wala page kholo"],
        "hi": ["स्टॉक रिसीविंग खोलो", "माल प्राप्ति वाली स्क्रीन खोलिए", "GRN वाला पेज खोलो"]}),
    ("purchase-order", "Purchase Order", {
        "en": ["open purchase order", "go to the PO screen", "take me to purchase orders", "I want to make an order, open its page"],
        "hinglish": ["purchase order kholo", "PO wali screen kholo", "order dene wala page kholo", "po ka page open karo"],
        "hi": ["परचेज़ ऑर्डर खोलो", "ऑर्डर वाली स्क्रीन खोलिए", "PO का पेज खोलो"]}),
    ("purchase-request", "Purchase Request", {
        "en": ["open purchase request", "go to the indent screen", "take me to purchase requests"],
        "hinglish": ["purchase request kholo", "indent wali screen kholo", "PR ka page open karo", "maal mangwane ki request wala page kholo"],
        "hi": ["परचेज़ रिक्वेस्ट खोलो", "इंडेंट वाली स्क्रीन खोलिए"]}),
    ("opd-billing", "OPD Billing", {
        "en": ["open OPD billing", "take me to the OPD bill page", "I want to make a consultation bill, open its page"],
        "hinglish": ["opd billing kholo", "opd bill banane wala page kholo", "OPD ka bill wali screen kholo", "opd biling khol do"],
        "hi": ["ओपीडी बिलिंग खोलो", "ओपीडी बिल वाली स्क्रीन खोलिए"]}),
    ("ipd-billing", "IPD Billing", {
        "en": ["open IPD billing", "go to the inpatient bill screen", "take me to discharge and IPD billing"],
        "hinglish": ["ipd billing kholo", "admitted patient ke bill wali screen kholo", "discharge wala page kholo", "ipd bil kholo"],
        "hi": ["आईपीडी बिलिंग खोलो", "भर्ती मरीज़ के बिल वाली स्क्रीन खोलिए"]}),
    ("medicine-sales", "Medicine Sales", {
        "en": ["open medicine sales", "take me to the pharmacy sales screen", "go to the counter sale page"],
        "hinglish": ["medicine sales kholo", "pharmacy ki sale wali screen kholo", "dawai bechne wala page kholo", "medicin sels khol do"],
        "hi": ["मेडिसिन सेल्स खोलो", "दवा बेचने वाली स्क्रीन खोलिए"]}),
    ("ipd-admission", "IPD Admission", {
        "en": ["open IPD admission", "take me to the admission screen", "go to the page where patients are admitted"],
        "hinglish": ["ipd admission kholo", "bharti wali screen kholo", "admission ka page open karo", "patient bharti karne wala page kholo"],
        "hi": ["आईपीडी एडमिशन खोलो", "भर्ती वाली स्क्रीन खोलिए"]}),
    ("patient-registration", "Patient Registration", {
        "en": ["open patient registration", "take me to the new patient registration page", "go to registration"],
        "hinglish": ["patient registration kholo", "naya mareez register karne wala page kholo", "registration ka page open karo",
                     "pateint registraton khol do"],
        "hi": ["पेशेंट रजिस्ट्रेशन खोलो", "नया मरीज़ रजिस्टर करने वाली स्क्रीन खोलिए"]}),
]
_MODULE_PAGES: list[tuple[str, str, dict[str, list[str]]]] = [
    ("vendor", "Vendor Master", {
        "en": ["open vendor master", "take me to the supplier master page", "go to the screen where suppliers are kept"],
        "hinglish": ["vendor master kholo", "supplier ki list wala page kholo", "vendar master open karo", "party master kholo"],
        "hi": ["वेंडर मास्टर खोलो", "सप्लायर वाली स्क्रीन खोलिए"]}),
    ("manufacturer", "Manufacturer Master", {
        "en": ["open manufacturer master", "go to the company master page"],
        "hinglish": ["manufacturer master kholo", "company master wala page kholo", "manufactuer master open karo"],
        "hi": ["मैन्युफैक्चरर मास्टर खोलो", "कंपनी मास्टर वाली स्क्रीन खोलिए"]}),
    ("rack", "Rack Master", {
        "en": ["open rack master", "go to the rack screen"],
        "hinglish": ["rack master kholo", "rack wali screen kholo", "rak master open karo"],
        "hi": ["रैक मास्टर खोलो", "रैक वाली स्क्रीन खोलिए"]}),
    ("item", "Item Master", {
        "en": ["open item master", "take me to the medicine master page"],
        "hinglish": ["item master kholo", "dawai master wala page kholo", "itam master open karo"],
        "hi": ["आइटम मास्टर खोलो", "दवा मास्टर वाली स्क्रीन खोलिए"]}),
]


def _open_pages() -> list[dict[str, Any]]:
    """Going to any screen in plain words, with typing mistakes: one open call, never "I cannot open it"."""
    assert {route for route, _, _ in _PAGES} == {s.route for s in SCREENS}  # every allowlisted screen is taught
    cases: list[dict[str, Any]] = []
    for route, title, banks in _PAGES:
        cases += _family(f"page-{route}-", banks, [("open_screen", {"screen": route})],
                         {lang: _OPENED[lang].format(title=title) for lang in LANGS},
                         tool="open_screen", navigate=True)
    for key, title, banks in _MODULE_PAGES:
        cases += _family(f"page-{key}-", banks, [(f"open_{key}_screen", {})],
                         {lang: _OPENED[lang].format(title=title) for lang in LANGS}, tool=f"open_{key}_screen")
    return cases


def cases() -> list[dict[str, Any]]:
    return [*_reports(), *_honest_limits(), *_which_one(), *_partial_tasks(), *_no_invented_help(), *_open_pages()]
