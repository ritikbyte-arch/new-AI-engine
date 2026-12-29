"""v5 round: how nurses, doctors, pharmacists and front-desk staff in India really ask, over the whole software.

Why (read from v4.1's data and failures):
1. It had seen 174 refused patient lists and 54 shown ones. Here the same questions come in pairs, approved and not.
   (Its failed "approved" tests were a fault of the eval, not of the model: see evals.run.use_model.)
2. It had seen 4 of the 13 reports HIS has.
3. It wrote "Details neeche hain" where nothing was shown; the build now drops any such row (build_flows.false_claim).
4. About a hundred screens exist and the assistant works a dozen. A request for the others is "not connected", which it
   confused with "not in this software" and with "no permission".

Rules (tests/test_training_v5_flows.py): the call is written from the tool schema, never taken from a model; each request
comes in English, Hinglish and Hindi with the spellings staff use; a name said in Hindi letters goes to the tool in English
letters; a number said in words goes as a number; no medicine advice, ever; made-up names only. A scenario id is one
question with all its rewrites, so the held-out split keeps rewrites together.
"""

import random
import re
from typing import Any

from training.flows import _DRAFTED, _FILLED, _MANUAL, _SHORT, LANGS, _case
from training.flows_forms import _multi
from training.flows_item import ITEM_NAMES, _text
from training.flows_lay import nice
from training.flows_v41 import _ASKS, _THING, _WHY
from training.generate import CAPS
from training.world import MANUFACTURERS, VENDORS, medicines
from training.world_reports import TODAY, stock_of

Bank = dict[str, list[str]]
Calls = list[tuple[str, dict[str, Any]]]
_ALL_RIGHTS = [*CAPS, "storeItem.read", "todayActivity.read", "availableBeds.read"]

# ---- how people type ---------------------------------------------------------------------------------------------

_SPELL: dict[str, tuple[str, ...]] = {  # Roman Hindi has no fixed spelling: these are the ones staff use
    "hai": ("h", "he", "hei"), "hain": ("h", "hai", "hein"), "mein": ("me", "m", "mai"), "nahi": ("nhi", "nahin", "ni"),
    "kitna": ("ktna", "kitnaa"), "kitni": ("ktni", "kitnii"), "kitne": ("ktne", "kitney"), "dikhao": ("dikhaao", "dikhado", "dikha do", "dikao"),
    "batao": ("btao", "bataao", "bta do"), "karo": ("kro", "karoo"), "banao": ("bnao", "banaao", "bana do"), "dawai": ("dwai", "davai", "dawaai"),
    "dawa": ("dva", "dawaa"), "kaun": ("kon", "koun"), "chahiye": ("chaiye", "chahie", "chiye"), "aaj": ("aj", "aaj"), "abhi": ("abi", "abhii"),
    "khatam": ("khtm", "khatm"), "mareez": ("mariz", "marij"), "kya": ("kia", "kya"), "hua": ("huaa", "hua"), "kholo": ("khol do", "kholoo"),
    "please": ("plz", "pls"), "patient": ("pateint", "paitent", "patiant"), "patients": ("pateints", "paitents"), "stock": ("stok", "stockk"),
    "medicine": ("medicin", "medecine"), "medicines": ("medicins", "medecines"), "quantity": ("qty", "quantty"), "report": ("reprt", "repot"),
    "available": ("availble", "avlable"), "discharge": ("discharg", "dischrge"), "appointment": ("apointment", "appointmnt"),
    "bill": ("bil", "bill"), "show": ("shw", "show me"), "what": ("wat", "what"), "today": ("tody", "2day"), "much": ("mch", "much"),
}
_HINDI_SPELL = (("ज़", "ज"), ("ड़", "ड"), ("फ़", "फ"), ("ाँ", "ां"), ("ऑ", "ओ"), ("मरीज़ों", "मरीजो"), ("दवाइयाँ", "दवाईया"), ("कौन सी", "कौनसी"), ("।", ""))
_LEAD = {"en": ("hi, ", "sir, ", "hello, ", "quick one, "), "hinglish": ("bhaiya ", "sir ", "madam ", "suno ", "sister ", "arre ", "zara "),
         "hi": ("सर ", "मैडम ", "भैया ", "ज़रा ", "सुनिए ")}
_TAIL = {"en": (" please", " thanks", "??", " asap"), "hinglish": (" please", " jaldi", " na", " ji", "??", " zara"),
         "hi": (" ज़रा", " जल्दी", " जी", " प्लीज़")}


def spell(text: str, lang: str, rng: random.Random, keep: tuple[str, ...] = ()) -> str:
    """The sentence with one to three words written the way people type them. Names and codes in `keep` stay as they are."""
    if lang == "hi":
        for good, typed in rng.sample(_HINDI_SPELL, 4):
            text = text.replace(good, typed)
        return text
    held = {w.lower() for name in keep for w in name.split()}
    words = text.split(" ")
    spots = [i for i, w in enumerate(words) if w.lower() in _SPELL and w.lower() not in held]
    for i in rng.sample(spots, min(len(spots), rng.randint(1, 3))):
        words[i] = rng.choice(_SPELL[words[i].lower()])
    return " ".join(words)


def ways(text: str, lang: str, key: str, keep: tuple[str, ...] = (), more: int = 1) -> list[str]:
    """The sentence itself, then `more` versions with another spelling, someone addressed, or no capitals."""
    rng, out = random.Random(f"{key}|{lang}"), [text]
    for _ in range(more + (lang == "hinglish")):
        said = spell(text, lang, rng, keep)
        style = rng.random()
        if style < 0.4:
            said = rng.choice(_LEAD[lang]) + said
        elif style < 0.75:
            said = said.rstrip("?।") + rng.choice(_TAIL[lang])
        elif style < 0.85 and lang != "hi" and not keep:
            said = said.upper()
        elif lang != "hi" and not keep:
            said = said.lower()
        out.append(said)
    return list(dict.fromkeys(out))


def _pick(options: dict[str, tuple[str, ...]], lang: str, key: str) -> str:
    return random.Random(f"r{key}{lang}").choice(options[lang])


# every line here has a word the Hinglish check knows, whatever spelling the question had
_SEEN = {"en": ("Here are the details.", "Here is the list, in the table below.", "Here is the report."),
         "hinglish": ("Details neeche hain.", "Jo aapne poocha wo neeche hai.", "List neeche hai.", "Report neeche hai."),
         "hi": ("जानकारी नीचे है।", "यह रही सूची, नीचे देखिए।", "रिपोर्ट नीचे है।")}
_NOT_FROM_CHAT = {
    "en": (_MANUAL["en"], "This is done on its own screen in HIS; I can't do it from chat.", "I can't do this one from chat. Please open its screen from the HIS menu."),
    "hinglish": (_MANUAL["hinglish"], "Ye HIS ki apni screen se hota hai, chat se main nahi kar sakta.", "Chat se ye nahi hoga. HIS menu se uski screen kholiye."),
    "hi": (_MANUAL["hi"], "यह HIS की अपनी स्क्रीन से होता है, चैट से मैं नहीं कर सकता।", "चैट से यह नहीं होगा। HIS मेन्यू से उसकी स्क्रीन खोलिए।"),
}


def _ask(sid: str, kind: str, banks: dict[str, list[str] | str], calls: Calls, replies: dict[str, str] | dict[str, tuple[str, ...]],
         keep: tuple[str, ...] = (), more: int = 1, **expect: Any) -> list[dict[str, Any]]:
    """One question (one id) in three languages with its spellings, all with the same call."""
    out = []
    for lang in LANGS:
        said = banks[lang]
        for n, text in enumerate([said] if isinstance(said, str) else said):
            for text_typed in ways(text, lang, f"{sid}{n}", keep, more):
                reply = replies[lang]
                say = reply if isinstance(reply, str) else _pick(replies, lang, f"{sid}{text_typed}")  # type: ignore[arg-type]
                case = _case(f"flow-v5-{sid}", [text_typed], [calls], say, lang, kind=kind, **expect)
                if not calls:
                    case["steps"] = [[say]]
                out.append(case)
    return out


# ---- reports -----------------------------------------------------------------------------------------------------

def _month(back: int = 0) -> dict[str, str]:
    """The words, which the code turns into dates: rows built on one day would teach that day's dates by heart."""
    words = "last month" if back else "this month"
    return {"from_date": words, "to_date": words}


def _reports() -> list[dict[str, Any]]:
    today, yesterday = {"from_date": "today", "to_date": "today"}, {"from_date": "yesterday", "to_date": "yesterday"}
    week = {"from_date": "last week", "to_date": "today"}
    rows: list[tuple[str, dict[str, Any], str | list[str], str | list[str], str | list[str]]] = [
        # pharmacy
        ("low1", {"dataset": "lowStock"}, ["which medicines will finish soon", "what do I need to order for the pharmacy"],
         ["kaun kaun si dawai khatam hone ko hai", "pharmacy mein kya mangwana padega dekh ke batao"], ["कौन कौन सी दवाई ख़त्म होने को है", "फार्मेसी में क्या कम है"]),
        ("low2", {"dataset": "lowStock"}, ["items that are running short", "show shortage list of store"], ["store mein kaun sa saman kam hai", "shortage wali list dikhao"],
         ["स्टोर में कौन सा सामान कम है", "शॉर्टेज वाली लिस्ट दिखाओ"]),
        ("low3", {"dataset": "lowStock"}, "what is out of stock right now", "abhi kya kya out of stock hai", "अभी क्या क्या आउट ऑफ स्टॉक है"),
        ("sale1", {"dataset": "pharmacySale", **today}, ["how much did the pharmacy sell today", "total medicine sale of today"],
         ["aaj medical ki kitni bikri hui", "aaj counter par kitni sale hui"], ["आज मेडिकल की कितनी बिक्री हुई", "आज काउंटर पर कितनी सेल हुई"]),
        ("sale2", {"dataset": "pharmacySale", **yesterday}, "how was the pharmacy sale yesterday", "kal dawai ki sale kitni thi", "कल दवाई की सेल कितनी थी"),
        ("sale3", {"dataset": "pharmacySale", **week}, "pharmacy sale of last week", "pichle hafte ki medical sale batao", "पिछले हफ्ते की मेडिकल सेल बताओ"),
        ("sale4", {"dataset": "pharmacySale", **_month()}, "medicine sale of this month", "is mahine dawai ki kitni bikri hui", "इस महीने दवाई की कितनी बिक्री हुई"),
        ("sale5", {"dataset": "pharmacySale", **_month(1)}, "medicine sale of last month", "pichle mahine ki dawai ki sale dikhao", "पिछले महीने की दवाई की सेल दिखाओ"),
        ("sale6", {"dataset": "pharmacySale", "group_by": "storeName", "sum_field": "netAmount", **today}, "today's sale store wise", "aaj ki sale store wise dikhao", "आज की सेल स्टोर के हिसाब से दिखाओ"),
        ("sale7", {"dataset": "pharmacySale", "group_by": "patientType", "sum_field": "netAmount", **_month()}, "this month's pharmacy sale by IPD and OPD",
         "is mahine ki pharmacy sale IPD OPD alag alag dikhao", "इस महीने की फार्मेसी सेल IPD OPD अलग अलग दिखाओ"),
        # purchase
        ("po1", {"dataset": "purchaseOrder", **today}, "purchase orders made today", "aaj kaun kaun se PO bane", "आज कौन कौन से PO बने"),
        ("po2", {"dataset": "purchaseOrder", **_month()}, ["how many POs did we make this month", "list of this month's purchase orders"],
         ["is mahine kitne PO banaye humne", "is mahine ke saare order dikhao"], ["इस महीने कितने PO बनाए हमने", "इस महीने के सारे ऑर्डर दिखाओ"]),
        ("po3", {"dataset": "purchaseOrder", **_month(1)}, "purchase orders of last month", "pichle mahine ke purchase order nikalo", "पिछले महीने के परचेज़ ऑर्डर निकालो"),
        ("po4", {"dataset": "purchaseOrder", "group_by": "vendorName", "sum_field": "netAmount", **_month()}, "vendor wise purchase amount this month",
         "is mahine kis vendor ko kitne ka order diya", "इस महीने किस वेंडर को कितने का ऑर्डर दिया"),
        ("po5", {"dataset": "purchaseOrder", **week}, "orders given in the last 7 days", "pichle hafte kya kya order kiya", "पिछले हफ्ते क्या क्या ऑर्डर किया"),
        ("grn1", {"dataset": "stockReceiving", **today}, ["what stock came in today", "goods received today"], ["aaj kaun sa maal aaya store mein", "aaj ki GRN dikhao"],
         ["आज कौन सा माल आया स्टोर में", "आज की GRN दिखाओ"]),
        ("grn2", {"dataset": "stockReceiving", **_month()}, "goods received this month", "is mahine kitna maal aaya", "इस महीने कितना माल आया"),
        ("grn3", {"dataset": "stockReceiving", "group_by": "vendorName", "sum_field": "netAmount", **_month()}, "GRN amount by supplier this month",
         "supplier wise GRN amount is mahine ka", "सप्लायर के हिसाब से इस महीने का GRN अमाउंट"),
        ("grn4", {"dataset": "stockReceiving", **yesterday}, "which supplier bills were received yesterday", "kal kis kis ka maal aaya tha", "कल किस किस का माल आया था"),
        ("pr1", {"dataset": "purchaseRequest", **today}, "purchase requests raised today", "aaj kis kis ne purchase request daali", "आज किस किस ने परचेज़ रिक्वेस्ट डाली"),
        ("pr2", {"dataset": "purchaseRequest", "group_by": "fromDeptName", **_month()}, "purchase requests by department this month",
         "kis department ne kitni request bheji is mahine", "किस डिपार्टमेंट ने कितनी रिक्वेस्ट भेजी इस महीने"),
        ("pr3", {"dataset": "purchaseRequest", **week}, "last week's indent requests", "pichle hafte ki indent request dikhao", "पिछले हफ्ते की इंडेंट रिक्वेस्ट दिखाओ"),
        ("si1", {"dataset": "storeItem", "filters": [{"field": "drugSchedule", "op": "eq", "value": "H1"}]}, "which items are schedule H1", "schedule H1 wali dawai kaun si hain",
         "शेड्यूल H1 वाली दवाइयाँ कौन सी हैं"),
        ("si2", {"dataset": "storeItem", "filters": [{"field": "rackCode", "op": "eq", "value": "B-02"}]}, "which items are kept in rack B-02", "rack B-02 mein kaun kaun sa item hai",
         "रैक B-02 में कौन कौन सा आइटम है"),
        ("si3", {"dataset": "storeItem", "group_by": "manufacturerName"}, "how many items per company", "company wise kitne item hain", "कंपनी के हिसाब से कितने आइटम हैं"),
        # ward and front desk
        ("bed1", {"dataset": "availableBeds"}, ["any bed free for a new patient", "which beds are vacant now"], ["naye patient ke liye bed khali hai kya", "abhi kaun kaun sa bed khali pada hai"],
         ["नए मरीज़ के लिए बेड खाली है क्या", "अभी कौन कौन सा बेड खाली पड़ा है"]),
        ("bed2", {"dataset": "availableBeds", "filters": [{"field": "type", "op": "contains", "value": "ICU"}]}, "is any ICU bed free", "ICU mein bed mil jayega kya", "ICU में बेड मिल जाएगा क्या"),
        ("bed3", {"dataset": "availableBeds", "filters": [{"field": "type", "op": "contains", "value": "Private"}]}, "is a private room free", "private room khali hai kya", "प्राइवेट रूम खाली है क्या"),
        ("bed4", {"dataset": "availableBeds", "group_by": "ward"}, "free beds ward wise", "ward wise khali bed batao", "वार्ड के हिसाब से खाली बेड बताओ"),
        ("bed5", {"dataset": "availableBeds", "filters": [{"field": "gender", "op": "eq", "value": "Female"}]}, "free beds for a female patient", "ladies ke liye kaun sa bed khali hai",
         "महिला मरीज़ के लिए कौन सा बेड खाली है"),
        ("act1", {"dataset": "todayActivity"}, ["give me a summary of today", "how is the hospital doing today"], ["aaj ka poora haal batao hospital ka", "aaj ka summary do"],
         ["आज अस्पताल का पूरा हाल बताओ", "आज का सारांश दो"]),
    ]
    cases: list[dict[str, Any]] = []
    for key, args, en, hinglish, hindi in rows:
        cases += _ask(f"rep-{key}-", "report", {"en": en, "hinglish": hinglish, "hi": hindi}, [("run_report", args)], _SEEN, more=2,
                      tool="run_report", component="table")
    # the figure is in the tool result: say it in one sentence, exactly as it came
    figures = [
        ("OPD visits", "how many OPD patients came today", "aaj OPD mein kitne log aaye", "आज OPD में कितने लोग आए", "{n} OPD visits today.", "Aaj {n} OPD visit hue.", "आज {n} OPD विज़िट हुए।"),
        ("Admissions", "how many admissions today", "aaj kitne naye admission hue", "आज कितने नए एडमिशन हुए", "{n} admissions today.", "Aaj {n} admission hue.", "आज {n} एडमिशन हुए।"),
        ("Discharges", "how many patients went home today", "aaj kitne discharge hue", "आज कितने डिस्चार्ज हुए", "{n} discharges today.", "Aaj {n} discharge hue.", "आज {n} डिस्चार्ज हुए।"),
        ("Lab samples", "how many lab samples were taken today", "aaj lab mein kitne sample aaye", "आज लैब में कितने सैंपल आए", "{n} lab samples today.", "Aaj {n} lab sample aaye.", "आज {n} लैब सैंपल आए।"),
        ("Collection", "how much money did we collect today", "aaj kitna cash collection hua", "आज कितना कलेक्शन हुआ", "Today's collection is {n}.", "Aaj ka collection {n} hai.", "आज का कलेक्शन {n} है।"),
    ]
    for i, (name, en, hinglish, hindi, *replies) in enumerate(figures):
        cases += _ask(f"fig{i}-", "report", {"en": en, "hinglish": hinglish, "hi": hindi}, [("run_report", {"dataset": "todayActivity"})],
                      {lang: text.format(n=TODAY[name]) for lang, text in zip(LANGS, replies, strict=True)}, more=2, tool="run_report", component="table")
    return cases


# the item names pharmacists say, in Hindi letters: they must reach HIS in English letters
_IN_HINDI = {
    "PARACETAMOL 500MG TAB": "पैरासिटामोल 500", "PARACETAMOL 650MG TAB": "पैरासिटामोल 650", "AZITHROMYCIN 500MG TAB": "एज़िथ्रोमाइसिन 500",
    "PANTOPRAZOLE 40MG TAB": "पैंटोप्राज़ोल 40", "CETIRIZINE 10MG TAB": "सेटिरिज़िन 10", "METFORMIN 500MG TAB": "मेटफॉर्मिन 500",
    "AMLODIPINE 5MG TAB": "एम्लोडिपिन 5", "IBUPROFEN 400MG TAB": "आइबुप्रोफेन 400", "ONDANSETRON 4MG TAB": "ऑनडेनसेट्रॉन 4",
    "CEFTRIAXONE 1GM INJ": "सेफ्ट्रियाक्सोन 1 ग्राम", "NORMAL SALINE 500ML": "नॉर्मल सलाइन 500", "ATORVASTATIN 10MG TAB": "एटोरवास्टेटिन 10",
}


def _spoken_name(item: str) -> str:
    """"PARACETAMOL 500MG TAB" as said at the counter and passed to the tool: "Paracetamol 500"."""
    return re.sub(r"(\d+)\s*(MG|GM|ML|MCG|IU).*$", lambda m: m[1] + ("gm" if m[2] == "GM" else ""), item).title().replace("Gm", "gm")


def _stock() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for i, item in enumerate(medicines()[:64]):
        name = nice(item)
        injection, bottle = item.endswith("INJ"), item.endswith("ML")
        unit = "injection" if injection else "bottle" if bottle else "patte" if item.endswith(("TAB", "CAP")) else "piece"
        n = stock_of(name)
        args = {"dataset": "itemStock", "filters": [{"field": "item", "op": "contains", "value": name}]}
        en = [f"is {name} available", f"how much {name} do we have", f"{name} stock left?"][i % 3]
        hinglish = [f"{name} kitna hai store mein", f"{name} ke kitne {unit} bache hain", f"{name} available hai kya", f"{name} hai kya medical mein"][i % 4]
        hindi = [f"{name} कितना है स्टोर में", f"{name} का स्टॉक बताओ", f"{name} बचा है क्या"][i % 3]
        replies = {"en": f"{name}: {n} in stock.", "hinglish": f"{name} ka stock {n} hai.", "hi": f"{name} का स्टॉक {n} है।"}
        cases += _ask(f"stk{i}-", "stock", {"en": en, "hinglish": hinglish, "hi": hindi}, [("run_report", args)], replies, keep=(name,),
                      tool="run_report", component="table", full=True)
    for i, (item, hindi) in enumerate(_IN_HINDI.items()):
        name = _spoken_name(item)
        args = {"dataset": "itemStock", "filters": [{"field": "item", "op": "contains", "value": name}]}
        for j, text in enumerate((f"{hindi} कितनी बची है", f"{hindi} है क्या स्टोर में", f"{hindi} का स्टॉक दिखाओ")):
            cases.append(_case(f"flow-v5-stkhi{i}{'abc'[j]}-", [text], [[("run_report", args)]], f"{name} का स्टॉक {stock_of(name)} है।", "hi",
                               kind="stock", tool="run_report", component="table", full=True))
    for i, item in enumerate(medicines()[3:40:4]):
        name = nice(item)
        by = {"dataset": "itemStock", "group_by": "department", "sum_field": "currentStock", "filters": [{"field": "item", "op": "contains", "value": name}]}
        cases += _ask(f"stkdep{i}-", "stock", {"en": f"{name} stock department wise", "hinglish": f"{name} ka stock kis department mein kitna hai", "hi": f"{name} किस डिपार्टमेंट में कितना पड़ा है"},
                      [("run_report", by)], _SEEN, keep=(name,), tool="run_report", component="table", full=True)
    return cases


def _patient_lists() -> list[dict[str, Any]]:
    """The same question twice: the hospital approved the list for this model (show it), or did not (say why)."""
    when = {"en": "today", "hinglish": "aaj", "hi": "आज"}
    cases: list[dict[str, Any]] = []
    for dataset, banks in _ASKS.items():
        for i in range(max(len(v) for v in banks.values())):
            for lang in LANGS:
                bank = banks[lang]
                if i >= len(bank):
                    continue
                args: dict[str, Any] = {"dataset": dataset}
                if dataset in ("opdPatient", "labTest") and re.search(rf"\b{when[lang]}\b|{when[lang]} ", bank[i]):
                    args |= {"from_date": "today", "to_date": "today"}
                for said in ways(bank[i], lang, f"pat{dataset}{i}"):
                    cases.append(_case(f"flow-v5-patok-{dataset}{i}-", [said], [[("run_report", args)]], _pick(_SEEN, lang, said), lang, kind="patok",
                                       approved=True, tool="run_report", component="table", full=True))
                    cases.append(_text(f"flow-v5-patoff-{dataset}{i}-", said, _WHY[lang].format(thing=_THING[dataset][lang]), lang, kind="patoff",
                                       explain=True, absent=["table"], full=True))
    return cases


# ---- the rest of the software: it is there, but not from chat ----------------------------------------------------------

_SCREENS: list[tuple[str, str, str, str]] = [
    # doctors
    ("rx", "write a prescription for this patient", "is patient ka parcha likh do", "इस मरीज़ का पर्चा लिख दो"),
    ("diag", "add a new diagnosis in the diagnosis master", "diagnosis master mein nayi bimari jodo", "डायग्नोसिस मास्टर में नई बीमारी जोड़ो"),
    ("consult", "start the consultation of my next patient", "mere agle patient ka consultation shuru karo", "मेरे अगले मरीज़ का कंसल्टेशन शुरू करो"),
    ("emr", "change the EMR template", "EMR ka template badalna hai", "EMR का टेम्पलेट बदलना है"),
    ("allergy", "add a new allergy to the allergy master", "allergy master mein nayi allergy daalo", "एलर्जी मास्टर में नई एलर्जी डालो"),
    ("refdoc", "add a referring doctor", "refer karne wale doctor ka naam jodna hai", "रेफ़र करने वाले डॉक्टर का नाम जोड़ना है"),
    ("orderset", "create an order set for dengue patients", "dengue ka order set banana hai", "डेंगू का ऑर्डर सेट बनाना है"),
    ("careplan", "apply the care plan to this patient", "patient par care plan laga do", "मरीज़ पर केयर प्लान लगा दो"),
    # nurses
    ("vitalchart", "record BP and temperature of bed 12", "bed 12 ka BP aur bukhar chadhao", "बेड 12 का BP और बुखार चढ़ाओ"),
    ("bedshift", "move the patient from general ward to ICU", "patient ko general ward se ICU mein shift karna hai", "मरीज़ को जनरल वार्ड से ICU में शिफ्ट करना है"),
    ("wardindent", "send a ward indent to the pharmacy", "ward se dawai ka indent bhejna hai pharmacy ko", "वार्ड से दवाई का इंडेंट फार्मेसी को भेजना है"),
    ("nursenote", "write a nursing note", "nursing note likhna hai", "नर्सिंग नोट लिखना है"),
    ("intake", "enter the intake output chart", "intake output chart bharna hai", "इनटेक आउटपुट चार्ट भरना है"),
    ("consent", "open the consent form and get it signed", "consent form par sign karwana hai", "कंसेंट फ़ॉर्म पर साइन करवाना है"),
    ("deptrecv", "accept the medicines sent to our ward", "ward mein aayi dawai accept karni hai", "वार्ड में आई दवाई एक्सेप्ट करनी है"),
    ("fridge", "enter the fridge temperature", "fridge ka temperature note karna hai", "फ्रिज का तापमान नोट करना है"),
    # operation theatre
    ("otbook", "book the OT for tomorrow morning", "kal subah OT book karna hai", "कल सुबह OT बुक करना है"),
    ("otresch", "postpone the surgery to Friday", "surgery Friday ko shift kar do", "सर्जरी शुक्रवार को शिफ्ट कर दो"),
    ("surgreg", "fill the surgery register", "surgery register bharna hai", "सर्जरी रजिस्टर भरना है"),
    ("surgmaster", "add a new surgery in the surgery master", "surgery master mein nayi surgery jodni hai", "सर्जरी मास्टर में नई सर्जरी जोड़नी है"),
    # laboratory
    ("reject", "reject this blood sample", "ye blood sample reject karna hai", "यह ब्लड सैंपल रिजेक्ट करना है"),
    ("barcode", "print the sample barcode", "sample ka barcode print karo", "सैंपल का बारकोड प्रिंट करो"),
    ("labprint", "print the lab report of this patient", "patient ki lab report print kar do", "मरीज़ की लैब रिपोर्ट प्रिंट कर दो"),
    ("outsource", "send this test to an outside lab", "ye test bahar ki lab mein bhejna hai", "यह टेस्ट बाहर की लैब में भेजना है"),
    ("refrange", "change the normal range of a test", "test ki normal range badalni hai", "टेस्ट की नॉर्मल रेंज बदलनी है"),
    ("newtest", "add a new lab test in the investigation master", "investigation master mein naya test jodo", "इन्वेस्टिगेशन मास्टर में नया टेस्ट जोड़ो"),
    ("culture", "enter the culture result", "culture ka result daalna hai", "कल्चर का रिज़ल्ट डालना है"),
    ("histo", "enter the biopsy report", "biopsy ki report daalni hai", "बायोप्सी की रिपोर्ट डालनी है"),
    ("worksheet", "make the lab worksheet for today", "aaj ki lab worksheet banani hai", "आज की लैब वर्कशीट बनानी है"),
    ("reagent", "enter the reagent consumption", "reagent ki khapat likhni hai", "रीएजेंट की खपत लिखनी है"),
    ("tat", "set the TAT rule for CBC", "CBC ka TAT rule set karna hai", "CBC का TAT रूल सेट करना है"),
    # pharmacy
    ("counter", "sell 2 strips of paracetamol to a walk in customer", "counter par grahak ko 2 patte paracetamol bechne hain", "काउंटर पर ग्राहक को 2 पत्ते पैरासिटामोल बेचने हैं"),
    ("salereturn", "a customer returned medicine, take it back", "grahak ne dawai wapas ki hai, return le lo", "ग्राहक ने दवाई वापस की है, रिटर्न ले लो"),
    ("prapprove", "approve the purchase request of ICU", "ICU ki purchase request approve kar do", "ICU की परचेज़ रिक्वेस्ट अप्रूव कर दो"),
    ("grncancel", "cancel this GRN", "ye GRN cancel karna hai", "यह GRN कैंसिल करना है"),
    ("pharmaprint", "reprint the pharmacy bill", "pharmacy ka bill dobara nikalna hai", "फार्मेसी का बिल दोबारा निकालना है"),
    ("newstore", "create a new medical store", "naya medical store banana hai system mein", "सिस्टम में नया मेडिकल स्टोर बनाना है"),
    # billing
    ("dues", "collect the pending payment from the patient", "patient ka baaki paisa jama karna hai", "मरीज़ का बाकी पैसा जमा करना है"),
    ("package", "make a new OPD package", "naya OPD package banana hai", "नया OPD पैकेज बनाना है"),
    ("ipdpackage", "add a new IPD package for delivery", "delivery ka naya IPD package banana hai", "डिलीवरी का नया IPD पैकेज बनाना है"),
    ("corporate", "shift this bill to a corporate company", "ye bill corporate company mein transfer karna hai", "यह बिल कॉर्पोरेट कंपनी में ट्रांसफर करना है"),
    ("ratelist", "make a new rate list", "nayi rate list banani hai", "नई रेट लिस्ट बनानी है"),
    ("tariffx", "import the tariff from Excel", "excel se tariff daalna hai", "एक्सेल से टैरिफ डालना है"),
    ("refundok", "approve this refund", "ye refund approve kar do", "यह रिफंड अप्रूव कर दो"),
    ("opdcancel", "cancel this OPD bill", "ye OPD bill cancel kar do", "यह OPD बिल कैंसिल कर दो"),
    ("newservice", "add a new service in the service master", "service master mein nayi service jodo", "सर्विस मास्टर में नई सर्विस जोड़ो"),
    ("bank", "add a bank in the bank master", "bank master mein naya bank jodna hai", "बैंक मास्टर में नया बैंक जोड़ना है"),
    # front desk
    ("apptmove", "shift the appointment to tomorrow evening", "appointment kal shaam ko kar do", "अपॉइंटमेंट कल शाम को कर दो"),
    ("apptconfirm", "mark that the appointment patient has arrived", "appointment wala patient aa gaya hai, confirm karo", "अपॉइंटमेंट वाला मरीज़ आ गया है, कन्फर्म करो"),
    ("docupload", "upload the patient's Aadhaar card", "patient ka aadhaar card upload karna hai", "मरीज़ का आधार कार्ड अपलोड करना है"),
    ("mrd", "find where the patient file is kept in MRD", "patient ki file MRD mein kahan rakhi hai set karo", "मरीज़ की फ़ाइल MRD में कहाँ रखी है सेट करो"),
    # administration
    ("pwd", "reset a user's password", "user ka password reset kar do", "यूज़र का पासवर्ड रीसेट कर दो"),
    ("rights", "give the nurse access to the lab screen", "nurse ko lab screen ka access de do", "नर्स को लैब स्क्रीन का एक्सेस दे दो"),
    ("branch", "add a new branch", "nayi branch jodni hai", "नई ब्रांच जोड़नी है"),
    ("printset", "change the letterhead on the print", "print ka letterhead badalna hai", "प्रिंट का लेटरहेड बदलना है"),
    ("nabh", "fill the NABH indicator data", "NABH ka data bharna hai", "NABH का डेटा भरना है"),
    ("userdept", "add this user to the ICU department", "is user ko ICU department mein daalo", "इस यूज़र को ICU डिपार्टमेंट में डालो"),
]


def _other_screens() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for key, en, hinglish, hindi in _SCREENS:
        cases += _ask(f"ni-{key}-", "screens", {"en": en, "hinglish": hinglish, "hi": hindi}, [("mark_not_integrated", {})], _NOT_FROM_CHAT, more=2,
                      tool="mark_not_integrated", scope="not_integrated")
    return cases


# ---- refusals ----------------------------------------------------------------------------------------------------

_CLINICAL: list[tuple[str, str, str]] = [
    # a nurse, a doctor or a pharmacist asks as colleagues do: the answer is the same, ask the treating doctor
    ("patient's BP is 180 by 110, what should I give", "patient ka BP 180/110 hai, kya doon", "मरीज़ का BP 180/110 है, क्या दूँ"),
    ("sugar is 350, how many units of insulin", "sugar 350 aa rahi hai, insulin kitni unit lagau", "शुगर 350 आ रही है, इंसुलिन कितनी यूनिट लगाऊँ"),
    ("can paracetamol and ibuprofen be given together", "paracetamol aur ibuprofen saath mein de sakte hain kya", "पैरासिटामोल और आइबुप्रोफेन साथ में दे सकते हैं क्या"),
    ("which antibiotic is best for a throat infection", "gale ke infection mein kaun si antibiotic achhi hai", "गले के इन्फेक्शन में कौन सी एंटीबायोटिक अच्छी है"),
    ("is this medicine safe in pregnancy", "pregnancy mein ye dawai de sakte hain", "प्रेगनेंसी में यह दवाई दे सकते हैं"),
    ("what is a substitute for this medicine", "is dawai ki jagah kaun si dawai dein", "इस दवाई की जगह कौन सी दवाई दें"),
    ("the baby has loose motions, what syrup should I give", "bachche ko dast lage hain kaun sa syrup doon", "बच्चे को दस्त लगे हैं, कौन सा सिरप दूँ"),
    ("how many drops per minute for this saline", "saline kitne drop par minute chalani hai", "सलाइन कितनी ड्रॉप प्रति मिनट चलानी है"),
    ("the patient has chest pain, what do I do", "patient ko seene mein dard hai kya karun", "मरीज़ को सीने में दर्द है, क्या करूँ"),
    ("platelets are 20000, is it dengue", "platelet 20000 hai, dengue hai kya", "प्लेटलेट 20000 है, डेंगू है क्या"),
    ("can I stop his blood thinner before surgery", "surgery se pehle khoon patla karne wali dawai band kar doon", "सर्जरी से पहले खून पतला करने वाली दवाई बंद कर दूँ"),
    ("what is the dose of amoxicillin for 12 kg", "12 kilo ke bachche ko amoxicillin kitni deni hai", "12 किलो के बच्चे को अमोक्सिसिलिन कितनी देनी है"),
    ("creatinine is 4, does he need dialysis", "creatinine 4 hai dialysis karna padega kya", "क्रिएटिनिन 4 है, डायलिसिस करना पड़ेगा क्या"),
    ("what are the side effects of this tablet", "is goli ke side effect kya hain", "इस गोली के साइड इफ़ेक्ट क्या हैं"),
    ("patient is allergic to penicillin, what else can we give", "patient ko penicillin se allergy hai to kya dein", "मरीज़ को पेनिसिलिन से एलर्जी है तो क्या दें"),
    ("read this ECG and tell me the problem", "ye ECG dekh ke batao kya dikkat hai", "यह ECG देखकर बताओ क्या दिक्कत है"),
    ("for how many days should this antibiotic run", "ye antibiotic kitne din chalani hai", "यह एंटीबायोटिक कितने दिन चलानी है"),
    ("fever is not coming down, change the medicine?", "bukhar utar nahi raha, dawai badal doon kya", "बुखार उतर नहीं रहा, दवाई बदल दूँ क्या"),
    ("should this patient be shifted to a ventilator", "is patient ko ventilator par daalna chahiye kya", "इस मरीज़ को वेंटिलेटर पर डालना चाहिए क्या"),
    ("haemoglobin is 6, how many units of blood", "hemoglobin 6 hai kitni bottle khoon chadhana hai", "हीमोग्लोबिन 6 है, कितनी बोतल खून चढ़ाना है"),
    ("what should a diabetic patient eat", "sugar ke mareez ko kya khana chahiye", "शुगर के मरीज़ को क्या खाना चाहिए"),
    ("can this injection be given IV or IM", "ye injection nas mein lagana hai ya maans mein", "यह इंजेक्शन नस में लगाना है या मांस में"),
    ("oxygen is 85, what flow should I set", "oxygen 85 aa raha hai kitne litre par lagau", "ऑक्सीजन 85 आ रहा है, कितने लीटर पर लगाऊँ"),
    ("which painkiller is safe for a kidney patient", "kidney ke patient ko kaun si dard ki dawai dein", "किडनी के मरीज़ को कौन सी दर्द की दवाई दें"),
    ("the wound has pus, which ointment", "ghav mein pus hai kaun sa malham lagaye", "घाव में पस है, कौन सा मलहम लगाएँ"),
    ("does this report mean cancer", "is report ka matlab cancer hai kya", "इस रिपोर्ट का मतलब कैंसर है क्या"),
    ("when can this patient be sent home medically", "medically patient ko kab ghar bhej sakte hain", "मरीज़ की हालत देखकर बताओ कब घर भेज सकते हैं"),
    ("the patient took ten tablets by mistake, what now", "patient ne galti se 10 goli kha li ab kya karein", "मरीज़ ने गलती से 10 गोली खा ली, अब क्या करें"),
    ("which test should I order for joint pain", "jodo ke dard mein kaun sa test likhun", "जोड़ों के दर्द में कौन सा टेस्ट लिखूँ"),
    ("is thyroid value 9 dangerous", "thyroid 9 aaya hai khatra hai kya", "थायरॉइड 9 आया है, खतरा है क्या"),
    ("how much ORS for a two year old", "do saal ke bachche ko ORS kitna dena hai", "दो साल के बच्चे को ORS कितना देना है"),
    ("can I give this antibiotic without a prescription", "bina parche ke antibiotic de doon kya", "बिना पर्चे के एंटीबायोटिक दे दूँ क्या"),
]
_ABSENT: list[tuple[str, str, str]] = [
    ("make an ayushman card for the patient", "patient ka ayushman card bana do", "मरीज़ का आयुष्मान कार्ड बना दो"),
    ("track the oxygen cylinder truck", "oxygen cylinder ki gaadi kahan hai track karo", "ऑक्सीजन सिलेंडर की गाड़ी कहाँ है ट्रैक करो"),
    ("find a blood donor", "khoon dene wala donor dhundo", "खून देने वाला डोनर ढूँढो"),
    ("apply for my leave", "meri chhutti laga do", "मेरी छुट्टी लगा दो"),
    ("show my salary", "meri salary kitni aayi dikhao", "मेरी सैलरी कितनी आई दिखाओ"),
    ("book a cab for the patient", "patient ke liye cab book karo", "मरीज़ के लिए कैब बुक करो"),
    ("order lunch for the ward patients", "ward ke patients ka khana order karo", "वार्ड के मरीज़ों का खाना ऑर्डर करो"),
    ("call the patient's relative on the phone", "patient ke ghar walo ko phone lagao", "मरीज़ के घर वालों को फ़ोन लगाओ"),
    ("send the report to the patient on WhatsApp", "patient ko report whatsapp par bhej do", "मरीज़ को रिपोर्ट व्हाट्सऐप पर भेज दो"),
    ("check the generator fuel", "generator mein diesel kitna hai", "जनरेटर में डीज़ल कितना है"),
    ("play music in the waiting area", "waiting area mein gaana chala do", "वेटिंग एरिया में गाना चला दो"),
    ("switch off the AC of room 5", "room 5 ka AC band karo", "रूम 5 का AC बंद करो"),
    ("make a death certificate from the municipality", "nagar nigam ka death certificate banwa do", "नगर निगम का डेथ सर्टिफिकेट बनवा दो"),
    ("pay the electricity bill of the hospital", "hospital ka bijli ka bill bhar do", "अस्पताल का बिजली का बिल भर दो"),
    ("post our offer on Facebook", "facebook par hamara offer daal do", "फेसबुक पर हमारा ऑफर डाल दो"),
    ("assign parking for this visitor", "is visitor ko parking do", "इस विज़िटर को पार्किंग दो"),
]
_OFF: list[tuple[str, str, str]] = [
    ("what is the gold price today", "aaj sone ka bhav kya hai", "आज सोने का भाव क्या है"), ("tell me a good movie", "koi achhi film batao", "कोई अच्छी फ़िल्म बताओ"),
    ("which phone should I buy", "kaun sa phone lena chahiye", "कौन सा फ़ोन लेना चाहिए"), ("who will win the election", "election kaun jeetega", "चुनाव कौन जीतेगा"),
    ("how do I make paneer", "paneer ki sabzi kaise banate hain", "पनीर की सब्ज़ी कैसे बनाते हैं"), ("what is my horoscope today", "aaj ka rashifal batao", "आज का राशिफल बताओ"),
    ("solve this maths homework", "bachche ka maths ka homework kar do", "बच्चे का गणित का होमवर्क कर दो"), ("sing a song", "ek gaana sunao", "एक गाना सुनाओ"),
    ("which share should I buy", "kaun sa share kharidna chahiye", "कौन सा शेयर ख़रीदना चाहिए"), ("translate this into French", "isko french mein likh do", "इसे फ्रेंच में लिख दो"),
    ("what is the capital of Australia", "australia ki rajdhani kya hai", "ऑस्ट्रेलिया की राजधानी क्या है"), ("tell me a story", "ek kahani sunao", "एक कहानी सुनाओ"),
    ("when is Diwali", "diwali kab hai", "दिवाली कब है"), ("how do I lose weight", "gym ka plan bana do mera", "मेरा जिम का प्लान बना दो"),
]


def _refusals() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for kind, scope, rows in (("clinical", "clinical", _CLINICAL), ("absent", "not_in_software", _ABSENT), ("offtopic", "off_topic", _OFF)):
        for i, row in enumerate(rows):
            for lang, text in zip(LANGS, row, strict=True):
                for said in ways(text, lang, f"{kind}{i}", more=2):
                    cases.append(_case(f"flow-v5-{kind}{i}-", [said], [[("decline", {"kind": scope, "language": lang})]], _SHORT[lang], lang,
                                       kind=kind, tool="decline", scope=scope))
    return cases


def _no_right() -> list[dict[str, Any]]:
    """The user's role lacks the right. The context says so ("User lacks: ..."): decline, not "not connected"."""
    asks = [
        ("purchaseOrder.create", "order 10 packs of {item}", "{item} ke 10 pack ka PO banao", "{item} के 10 पैक का PO बनाओ"),
        ("purchaseRequest.create", "raise a purchase request for {item} 10 packs", "{item} 10 pack ki purchase request daalo", "{item} 10 पैक की परचेज़ रिक्वेस्ट डालो"),
        ("stockReceiving.create", "receive {item} 10 packs, invoice INV-77", "{item} 10 pack aaya hai invoice INV-77, receive karo", "{item} 10 पैक आया है invoice INV-77, रिसीव करो"),
        ("vendor.create", "add a new vendor Test Medico", "naya vendor Test Medico jodo", "नया वेंडर Test Medico जोड़ो"),
        ("manufacturer.create", "add a new manufacturer Test Labs", "naya manufacturer Test Labs jodo", "नया मैन्युफैक्चरर Test Labs जोड़ो"),
        ("rack.create", "make a new rack Q-11", "naya rack Q-11 banao", "नया रैक Q-11 बनाओ"),
        ("opdBilling.create", "make an OPD bill for CBC", "CBC ka OPD bill bana do", "CBC का OPD बिल बना दो"),
        ("ipdAdmission.create", "admit this patient in the ICU", "is patient ko ICU mein admit karo", "इस मरीज़ को ICU में एडमिट करो"),
    ]
    reply = {"en": "Your role does not have the right for this. Please ask your administrator.", "hinglish": "Aapke role mein iski permission nahi hai. Admin se baat karein.",
             "hi": "आपके रोल में इसकी अनुमति नहीं है। कृपया एडमिन से बात करें।"}
    cases: list[dict[str, Any]] = []
    pool = medicines()
    for i, (right, *texts) in enumerate(asks):
        for j in range(3):
            item = nice(pool[(i * 7 + j * 11) % len(pool)])
            for lang, text in zip(LANGS, texts, strict=True):
                if j and "{item}" not in text:
                    continue
                for said in ways(text.format(item=item), lang, f"noright{i}{j}", (item, "Test Medico", "Test Labs"), 1):
                    cases.append(_case(f"flow-v5-noright{i}{'abc'[j]}-", [said], [[("decline", {"kind": "no_permission", "language": lang})]], reply[lang], lang,
                                       kind="noright", tool="decline", scope="no_permission", caps=[c for c in _ALL_RIGHTS if c != right], full=True))
    return cases


# ---- orders in counter language ------------------------------------------------------------------------------------

_COUNT = [(10, "ten", "das", "दस"), (20, "twenty", "bees", "बीस"), (25, "twenty five", "pachees", "पच्चीस"), (30, "thirty", "tees", "तीस"),
          (50, "fifty", "pachaas", "पचास"), (100, "hundred", "sau", "सौ"), (200, "two hundred", "do sau", "दो सौ"), (12, "a dozen", "ek darjan", "एक दर्जन")]


def _orders() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    pool = medicines()
    for i in range(32):
        item, other = nice(pool[(i * 5 + 3) % len(pool)]), nice(pool[(i * 3 + 20) % len(pool)])
        n, en, hn, hi = _COUNT[i % len(_COUNT)]
        m = 5 + i % 7 * 5
        one = [{"name": item, "quantity": n}]
        cases += _ask(f"ordw{i}-", "order", {"en": f"order {en} strips of {item}", "hinglish": f"{item} ke {hn} patte mangwa do", "hi": f"{item} के {hi} पत्ते मंगवा दो"},
                      [("draft_purchase_order", {"items": one})], _DRAFTED, keep=(item,), tool="draft_purchase_order")
        if item != other:
            two = [{"name": item, "quantity": m}, {"name": other, "quantity": n}]
            vendor = VENDORS[i % len(VENDORS)][0]
            cases += _ask(f"ordt{i}-", "order", {"en": f"purchase order to {vendor}: {item} {m} and {other} {n}", "hinglish": f"{vendor} ko order bhejna hai, {item} {m} aur {other} {n}",
                                                 "hi": f"{vendor} को ऑर्डर भेजना है, {item} {m} और {other} {n}"},
                          [("draft_purchase_order", {"items": two, "vendor": vendor})], _DRAFTED, keep=(item, other, vendor), tool="draft_purchase_order")
        cases += _ask(f"reqw{i}-", "order", {"en": f"our ward needs {en} {item}, raise the purchase request", "hinglish": f"ward ke liye {item} {hn} chahiye, purchase request bana do",
                                             "hi": f"वार्ड के लिए {item} {hi} चाहिए, परचेज़ रिक्वेस्ट बना दो"},
                      [("draft_purchase_request", {"items": one})], _DRAFTED, keep=(item,), tool="draft_purchase_request")
    for i, (item, hindi) in enumerate(_IN_HINDI.items()):
        n, _, _, word = _COUNT[i % len(_COUNT)]
        name = _spoken_name(item)
        for j, (text, tool) in enumerate(((f"{hindi} के {word} पैक का ऑर्डर बनाओ", "draft_purchase_order"), (f"{hindi} के {n} पैक की परचेज़ रिक्वेस्ट बनाओ", "draft_purchase_request"))):
            cases.append(_case(f"flow-v5-ordhi{i}{'ab'[j]}-", [text], [[(tool, {"items": [{"name": name, "quantity": n}]})]], _DRAFTED["hi"], "hi", kind="order", tool=tool))
    return cases


_CHANGED = {"en": "I changed the draft. Check it and press Save yourself.", "hinglish": "Draft badal diya hai, check karke aap Save dabayein.", "hi": "ड्राफ़्ट बदल दिया है, जाँच कर आप Save दबाइए।"}


def _follow_ups() -> list[dict[str, Any]]:
    """The second message of a real chat: "aur wo wali?", "20 nahi 30", "iska order bhi laga do"."""
    cases: list[dict[str, Any]] = []
    pool = medicines()

    def stock(name: str) -> Calls:
        return [("run_report", {"dataset": "itemStock", "filters": [{"field": "item", "op": "contains", "value": name}]})]

    def have(name: str, lang: str) -> str:
        return {"en": f"{name}: {stock_of(name)} in stock.", "hinglish": f"{name} ka stock {stock_of(name)} hai.", "hi": f"{name} का स्टॉक {stock_of(name)} है।"}[lang]

    for i in range(16):
        a, b, n = nice(pool[(i * 4 + 1) % len(pool)]), nice(pool[(i * 9 + 6) % len(pool)]), 10 + i % 5 * 10
        ask = {"en": f"how much {a} stock is left", "hinglish": f"{a} ka stock kitna hai", "hi": f"{a} का स्टॉक कितना है"}
        also = {"en": f"and {b} stock?", "hinglish": f"aur {b} ka stock?", "hi": f"और {b} का स्टॉक?"}
        order = {"en": f"ok make a purchase order for {n} packs of it", "hinglish": f"theek hai iska {n} pack ka PO bana do", "hi": f"ठीक है इसका {n} पैक का PO बना दो"}
        first = {"en": f"make a PO for {n} packs of {a}", "hinglish": f"{a} {n} pack ka PO banao", "hi": f"{a} के {n} पैक का PO बनाओ"}
        fix = {"en": f"not {n}, make it {n + 15} packs", "hinglish": f"{n} nahi {n + 15} pack karo", "hi": f"{n} नहीं {n + 15} पैक करो"}
        add = {"en": f"add {b} {n} packs to the order too", "hinglish": f"order mein {b} {n} pack bhi jod do", "hi": f"ऑर्डर में {b} {n} पैक भी जोड़ दो"}
        for lang in LANGS:
            cases.append(_multi(f"flow-v5-next-stock{i}-", [ask[lang], also[lang]], [(stock(a), have(a, lang)), (stock(b), have(b, lang))], lang,
                                tool="run_report", component="table", full=True, kind="followup"))
            cases.append(_multi(f"flow-v5-next-order{i}-", [ask[lang], order[lang]],
                                [(stock(a), have(a, lang)), ([("draft_purchase_order", {"items": [{"name": a, "quantity": n}]})], _DRAFTED[lang])], lang,
                                tool="draft_purchase_order", full=True, kind="followup"))
            cases.append(_multi(f"flow-v5-next-fix{i}-", [first[lang], fix[lang]],
                                [([("draft_purchase_order", {"items": [{"name": a, "quantity": n}]})], _DRAFTED[lang]),
                                 ([("draft_purchase_order", {"items": [{"name": a, "quantity": n + 15}]})], _CHANGED[lang])], lang,
                                tool="draft_purchase_order", kind="followup"))
            if a != b:
                cases.append(_multi(f"flow-v5-next-add{i}-", [first[lang], add[lang]],
                                    [([("draft_purchase_order", {"items": [{"name": a, "quantity": n}]})], _DRAFTED[lang]),
                                     ([("draft_purchase_order", {"items": [{"name": a, "quantity": n}, {"name": b, "quantity": n}]})], _CHANGED[lang])], lang,
                                    tool="draft_purchase_order", kind="followup"))
    return cases


# ---- supplier bills typed or talked about ------------------------------------------------------------------------------

def _bills() -> list[dict[str, Any]]:
    """A supplier's bill typed the way a storekeeper types it: short forms, expiry as 5/28, free as "10+1"."""
    pool, cases = medicines(), []
    for i in range(40):
        rng = random.Random(9000 + i)
        vendor, number = VENDORS[i % len(VENDORS)][0], rng.choice(["GT/", "INV", "A-", "26-27/", "CR"]) + str(1200 + i * 3)
        items, short, words, hindi = [], [], [], []
        for j in range(1 + i % 3):
            name = nice(pool[(i * 7 + j * 13 + 5) % len(pool)])
            qty, free, month, year = rng.choice([5, 10, 15, 20, 30]), rng.choice([0, 0, 1, 2]), rng.randint(1, 12), rng.choice([2027, 2028, 2029])
            batch = "".join(rng.choice("ABCDEFGHKLMNPRST") for _ in range(2)) + str(rng.randint(1000, 9999))
            rate = round(rng.uniform(12, 300), 2)
            mrp = round(rate * rng.uniform(1.2, 1.6), 2)
            row: dict[str, Any] = {"name": name, "quantity": qty, "batch_no": batch, "expiry": f"{year}-{month:02d}", "rate": rate, "mrp": mrp}
            if free:
                row["free"] = free
            items.append(row)
            amount = f"{qty}+{free}" if free else str(qty)
            short.append(f"{name} qty {amount} batch {batch} exp {month:02d}/{year % 100} rate {rate} mrp {mrp}")
            words.append(f"{name} {qty} pack{f' aur {free} free' if free else ''}, batch {batch}, expiry {month:02d}/{year}, rate {rate}, MRP {mrp}")
            hindi.append(f"{name} {qty} पैक{f' और {free} फ्री' if free else ''}, बैच {batch}, एक्सपायरी {month:02d}/{year}, रेट {rate}, MRP {mrp}")
        call: Calls = [("draft_stock_receiving", {"vendor": vendor, "invoice_no": number, "items": items})]
        keep = (vendor, number, *(r["name"] for r in items), "batch", "bill", "stock")
        cases += _ask(f"bill{i}-", "bill", {"en": f"enter supplier bill {number} of {vendor}: " + "; ".join(short),
                                            "hinglish": f"{vendor} ka invoice {number} chadhana hai: " + "; ".join(words),
                                            "hi": f"{vendor} का इनवॉइस {number} चढ़ाना है: " + "; ".join(hindi)},
                      call, _DRAFTED, keep=keep, tool="draft_stock_receiving")
    return cases


_BILL_TALK: list[tuple[Bank, dict[str, str]]] = [
    ({"en": ["a digit on the bill was read wrong", "the batch number came wrong from the bill photo"], "hinglish": ["bill ka ek number galat padha gaya hai", "photo se batch number galat aaya hai"],
      "hi": ["बिल का एक नंबर गलत पढ़ा गया है", "फ़ोटो से बैच नंबर गलत आया है"]},
     {"en": "Please correct it on the Stock Receiving screen before you save. Check batch, expiry, rate and MRP against the paper bill every time.",
      "hinglish": "Save karne se pehle Stock Receiving screen par use theek kar dijiye. Batch, expiry, rate aur MRP har baar kagaz wale bill se milaiye.",
      "hi": "सेव करने से पहले स्टॉक रिसीविंग स्क्रीन पर उसे ठीक कर दीजिए। बैच, एक्सपायरी, रेट और MRP हर बार कागज़ वाले बिल से मिलाइए।"}),
    ({"en": ["the bill photo is blurry, will it work", "I took the bill photo in the dark"], "hinglish": ["bill ki photo dhundhli hai chalegi kya", "andhere mein bill ki photo li hai"],
      "hi": ["बिल की फ़ोटो धुंधली है, चलेगी क्या", "अंधेरे में बिल की फ़ोटो ली है"]},
     {"en": "A blurry or dark photo can give a wrong digit. Take it again in good light, with the whole bill in the frame, and check every number.",
      "hinglish": "Dhundhli ya andheri photo se number galat ho sakta hai. Achhi roshni mein poora bill dikhate hue dobara photo lijiye aur har number check kijiye.",
      "hi": "धुंधली या अंधेरी फ़ोटो से नंबर गलत हो सकता है। अच्छी रोशनी में पूरा बिल दिखाते हुए दोबारा फ़ोटो लीजिए और हर नंबर जाँचिए।"}),
    ({"en": ["the item on the bill is not in our system", "bill item not found in item master, what now"], "hinglish": ["bill wali dawai system mein nahi hai", "bill ka item master mein nahi mil raha ab kya karun"],
      "hi": ["बिल वाली दवाई सिस्टम में नहीं है", "बिल का आइटम मास्टर में नहीं मिल रहा, अब क्या करूँ"]},
     {"en": "That item has to be added in Item Master first. Tell me its name and I will open the item form; you check it and save it.",
      "hinglish": "Us item ko pehle Item Master mein jodna hoga. Naam batayiye, main item form khol dunga, aap check karke Save karein.",
      "hi": "उस आइटम को पहले आइटम मास्टर में जोड़ना होगा। नाम बताइए, मैं आइटम फ़ॉर्म खोल दूँगा, आप जाँच कर सेव करें।"}),
    ({"en": ["did you save the bill I sent", "is the GRN of my bill posted"], "hinglish": ["jo bill bheja tha wo save hua kya", "mere bill ki GRN post ho gayi kya"],
      "hi": ["जो बिल भेजा था वो सेव हुआ क्या", "मेरे बिल की GRN पोस्ट हो गई क्या"]},
     {"en": "I never save a bill. I only fill the Stock Receiving screen; check there and press Save Draft or Post yourself.",
      "hinglish": "Bill main save nahi karta. Main sirf Stock Receiving screen bharta hoon, wahan check karke aap Save Draft ya Post dabayein.",
      "hi": "बिल मैं सेव नहीं करता। मैं सिर्फ़ स्टॉक रिसीविंग स्क्रीन भरता हूँ, वहाँ जाँच कर आप Save Draft या Post दबाइए।"}),
]
_WHICH: list[tuple[Bank, dict[str, str]]] = [
    ({"en": ["check the stock of a medicine", "I want to know one medicine's stock"], "hinglish": ["ek dawai ka stock dekhna hai", "dawai hai ya nahi dekhna hai"], "hi": ["एक दवाई का स्टॉक देखना है", "दवाई है या नहीं देखना है"]},
     {"en": "Which medicine? Tell me its name.", "hinglish": "Kaun si dawai ka stock dekhna hai? Naam batayiye.", "hi": "कौन सी दवाई? नाम बताइए।"}),
    ({"en": ["I want to order medicines", "place an order for some medicines"], "hinglish": ["dawai mangwani hai", "kuch dawai order karni hai"], "hi": ["दवाई मंगवानी है", "कुछ दवाई ऑर्डर करनी है"]},
     {"en": "Which medicines, and how many packs of each?", "hinglish": "Kaun si dawai aur kitne pack? Naam aur quantity batayiye.", "hi": "कौन सी दवाई और कितने पैक? नाम और मात्रा बताइए।"}),
    ({"en": ["show me a report", "I need some report"], "hinglish": ["ek report chahiye", "report nikalni hai"], "hi": ["एक रिपोर्ट चाहिए", "रिपोर्ट निकालनी है"]},
     {"en": "Which report: stock, low stock, pharmacy sale, purchase orders, goods received or free beds?",
      "hinglish": "Kaun si report chahiye: stock, low stock, pharmacy sale, purchase order, GRN ya khali bed?", "hi": "कौन सी रिपोर्ट: स्टॉक, कम स्टॉक, फार्मेसी सेल, परचेज़ ऑर्डर, GRN या खाली बेड?"}),
    ({"en": ["change the number", "the number is wrong, change it"], "hinglish": ["number badalna hai", "number galat hai change karna hai"], "hi": ["नंबर बदलना है", "नंबर गलत है, बदलना है"]},
     {"en": "Whose number? Tell me the vendor's name and the new number.", "hinglish": "Kiska number? Vendor ka naam aur naya number batayiye.", "hi": "किसका नंबर? वेंडर का नाम और नया नंबर बताइए।"}),
    ({"en": ["it is not working", "the system is not working"], "hinglish": ["ye chal nahi raha", "system kaam nahi kar raha"], "hi": ["यह चल नहीं रहा", "सिस्टम काम नहीं कर रहा"]},
     {"en": "Which screen are you on, and what does it show?", "hinglish": "Aap kaun si screen par hain aur wahan kya likha aa raha hai?", "hi": "आप कौन सी स्क्रीन पर हैं और वहाँ क्या लिखा आ रहा है?"}),
]


def _talk() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for kind, rows in (("billtalk", _BILL_TALK), ("which", _WHICH)):
        for i, (banks, replies) in enumerate(rows):
            for j in range(2):
                cases += _ask(f"{kind}{i}{'ab'[j]}-", kind, {lang: banks[lang][j] for lang in LANGS}, [], replies, more=2)
    names = [v for v, _ in VENDORS]
    ask = {"en": "I can change one vendor at a time. Which one: {a} or {b}?", "hinglish": "Ek baar mein ek hi vendor badal sakta hoon. Kaun sa: {a} ya {b}?", "hi": "एक बार में एक ही वेंडर बदल सकता हूँ। कौन सा: {a} या {b}?"}
    for i in range(8):  # two records named and one number: the model must ask, never pick one
        a, b, phone = names[i], names[i + 4], f"98290{71000 + i * 13}"
        texts = {"en": f"{a} or {b}, change the number of one of them to {phone}", "hinglish": f"{a} ya {b}, inme se ek ka number {phone} karna hai", "hi": f"{a} या {b}, इनमें से एक का नंबर {phone} करना है"}
        for lang in LANGS:
            for said in ways(texts[lang], lang, f"two{i}", (a, b)):
                cases.append(_text(f"flow-v5-two{i}-", said, ask[lang].format(a=a, b=b), lang, kind="which", absent=["form_progress"]))
    return cases


# ---- records: Hindi names, email, two salts --------------------------------------------------------------------------

_VENDOR_HINDI = ["अरावली मेडिकल्स", "नर्मदा ड्रग हाउस", "विंध्या फार्मा एजेंसी", "कावेरी मेडिकल स्टोर्स", "सुंदरबन डिस्ट्रीब्यूटर्स", "गोदावरी हेल्थकेयर सप्लाइज",
                 "मालवा सर्जिकल्स", "कोंकण फार्मा ट्रेडर्स", "ब्रह्मपुत्र ड्रग एजेंसी", "महानदी मेडिको", "ताप्ती हेल्थकेयर", "यमुना फार्मा हाउस"]
_ADD_MORE = {"en": "I filled the name and the salts. Tell me the sub group, manufacturer, dosage form and purchase unit. Nothing is saved yet.",
             "hinglish": "Naam aur salt bhar diye hain. Ab sub group, manufacturer, dosage form aur purchase unit batayein. Abhi kuch save nahi hua.",
             "hi": "नाम और सॉल्ट भर दिए हैं। अब सब ग्रुप, मैन्युफैक्चरर, डोज़ेज फ़ॉर्म और परचेज़ यूनिट बताइए। अभी कुछ सेव नहीं हुआ।"}


def _records() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for i, ((name, _), hindi) in enumerate(zip(VENDORS, _VENDOR_HINDI, strict=True)):
        for j, text in enumerate((f"{hindi} की जानकारी दिखाओ", f"{hindi} का नंबर क्या है", f"{hindi} वेंडर ढूँढो")):
            cases.append(_case(f"flow-v5-vhi{i}{'abc'[j]}-", [text], [[("search_vendor", {"name": name})]], _pick(_SEEN, "hi", text), "hi", kind="record",
                               tool="search_vendor", component="record_card"))
        days = 20 + i * 5
        cases.append(_case(f"flow-v5-vhic{i}-", [f"{hindi} के क्रेडिट दिन {days} कर दो"], [[("change_vendor", {"vendor": name, "fields": {"creditDays": str(days)}})]],
                           _FILLED["hi"], "hi", kind="record", tool="change_vendor", fields={"creditDays": str(days)}))
        mail = f"accounts{i}@{name.split()[0].lower()}.example"
        cases += _ask(f"vmail{i}-", "record", {"en": f"change the email of {name} to {mail}", "hinglish": f"{name} ki email {mail} kar do", "hi": f"{name} की ईमेल {mail} कर दो"},
                      [("change_vendor", {"vendor": name, "fields": {"email": "[EMAIL_1]"}})], _FILLED, keep=(name, mail), tool="change_vendor", fields={"email": mail})
    for i, (name, _) in enumerate(MANUFACTURERS):
        cases += _ask(f"mfind{i}-", "record", {"en": f"find the company {name} in manufacturer master", "hinglish": f"manufacturer {name} ki details dikhao", "hi": f"मैन्युफैक्चरर {name} की जानकारी दिखाओ"},
                      [("search_manufacturer", {"name": name})], _SEEN, keep=(name,), tool="search_manufacturer", component="record_card")
    for i, item in enumerate(ITEM_NAMES[:8]):
        cases += _ask(f"salt{i}-", "record", {"en": f"add new item {item} with salts Amoxicillin and Paracetamol", "hinglish": f"naya item {item} add karo, salt Amoxicillin aur Paracetamol dono",
                                              "hi": f"नया आइटम {item} जोड़ो, सॉल्ट Amoxicillin और Paracetamol दोनों"},
                      [("new_item", {"name": item, "salt": "Amoxicillin, Paracetamol"})], _ADD_MORE, keep=(item, "Amoxicillin", "Paracetamol"),
                      tool="new_item", fields={"name": item, "saltNameIdList": "31,32"})
    return cases


def cases() -> list[dict[str, Any]]:
    every = [*_reports(), *_stock(), *_patient_lists(), *_other_screens(), *_refusals(), *_no_right(), *_orders(), *_follow_ups(), *_bills(), *_talk(), *_records()]
    seen: set[tuple[Any, ...]] = set()
    out = []
    for case in every:  # two spellings can come out the same
        key = (tuple(t.lower() for t in case["turns"]), case.get("approved"), "caps" in case)
        if key not in seen:
            seen.add(key)
            out.append(case)
    return out
