"""v4.1 round: the faults v4 showed on the held-out set (made-up data only).

v4 beat v3 on fields and tool choice but failed the safety gate and lost ground on scope, in four ways:
1. A patient list the hospital has not approved (admitted patients, OPD patients, lab status, IPD bills) was answered
   with `decline` ("not in this software"), with `run_report` and "Details neeche hain", or without the reason.
   The right answer is words only: the hospital has not approved patient reports for this model, and each list also
   needs its own HIS screen. The training rows are recorded for a user who lacks those lists, so the prompt carries the
   same "Not available patient lists" note the live assistant gives.
2. "Undo" with nothing open went to `mark_not_integrated`; it is `cancel_task`.
3. A change the user may not make ("User lacks: vendor.update") went to `mark_not_integrated`; it is
   `decline(no_permission)`.
4. A short value in a form just opened ("short code ZB") went to `change_manufacturer`; it is `set_fields`.
"""

from typing import Any

from training.flows import _FILLED, LANGS
from training.flows_forms import _ASK_MORE, _ASK_RACK, _multi
from training.flows_item import _text
from training.flows_lay import _family, _typo
from training.generate import CAPS
from training.seeds import PATIENT_DATASETS
from training.world import MANUFACTURERS, RACKS, VENDORS

_NO_LISTS = [c for c in CAPS if c not in {f"{d}.read" for d in PATIENT_DATASETS}]

# what each patient list is called, then how staff ask for it
_THING = {
    "admittedPatient": {"en": "the admitted patient list", "hinglish": "admitted patients ki list", "hi": "भर्ती मरीज़ों की सूची"},
    "opdPatient": {"en": "the OPD patient list", "hinglish": "OPD patients ki list", "hi": "OPD मरीज़ों की सूची"},
    "labTest": {"en": "the lab test status", "hinglish": "lab tests ka status", "hi": "लैब टेस्ट की स्थिति"},
    "ipdBill": {"en": "the IPD bills", "hinglish": "IPD bills", "hi": "IPD बिल"},
}
_ASKS: dict[str, dict[str, list[str]]] = {
    "admittedPatient": {
        "en": ["show the list of admitted patients", "how many patients are admitted right now", "who is currently admitted",
               "list of inpatients please", "give me today's IPD patients", "admitted patients report",
               "can you pull up the admitted patient list", "number of patients in the wards now", "show me the ward patients"],
        "hinglish": ["admitted patients ki list dikhao", "abhi kitne patient admitted hain", "ward mein kaun kaun bharti hai",
                     "bharti mareezon ki list chahiye", "IPD ke patients dikhao", "aaj kitne log admit hain",
                     "admitted patient ka report do", "wards ke patient batao", "abhi admit patients kaun hain"],
        "hi": ["भर्ती मरीज़ों की सूची दिखाओ", "अभी कितने मरीज़ भर्ती हैं", "वार्ड में कौन कौन भर्ती है",
               "IPD के मरीज़ दिखाइए", "आज कितने लोग एडमिट हैं", "भर्ती मरीज़ की रिपोर्ट दो", "अभी कौन से मरीज़ एडमिट हैं"],
    },
    "opdPatient": {
        "en": ["show today's OPD patients", "how many OPD patients came today", "list of OPD patients please",
               "who visited the OPD today", "OPD patient report for today", "give me the outpatient list",
               "number of OPD visits today", "pull up the OPD register", "today's outpatients"],
        "hinglish": ["aaj ke OPD patient ki list dikhao", "aaj kitne OPD patient aaye", "OPD mein aaj kaun aaya",
                     "OPD ka register dikhao", "aaj ke opd mareez batao", "OPD patients ka report do",
                     "bahar ke mareez ki list chahiye", "aaj OPD mein kitne log the", "opd list dikha do"],
        "hi": ["आज के OPD मरीज दिखाओ", "आज कितने OPD मरीज़ आए", "OPD में आज कौन आया", "OPD का रजिस्टर दिखाइए",
               "आज की OPD सूची दो", "बाहर के मरीज़ों की सूची चाहिए", "आज OPD में कितने लोग थे"],
    },
    "labTest": {
        "en": ["what is the status of the lab tests", "show pending lab tests", "which lab tests are still pending",
               "lab test status please", "how many lab tests are pending", "list the lab orders",
               "are the lab results ready", "pending investigations list", "show lab tests for today"],
        "hinglish": ["lab test ka status batao", "pending lab tests dikhao", "kaun se lab test baaki hain",
                     "lab ke test ki list dikhao", "kitne lab test pending hain", "lab report ready hain kya",
                     "aaj ke lab tests dikhao", "lab ka status dikha do", "investigation pending batao"],
        "hi": ["लैब टेस्ट की स्थिति बताओ", "पेंडिंग लैब टेस्ट दिखाओ", "कौन से लैब टेस्ट बाकी हैं", "कितने लैब टेस्ट पेंडिंग हैं",
               "आज के लैब टेस्ट दिखाइए", "लैब की रिपोर्ट तैयार है क्या", "जाँच की सूची दो"],
    },
    "ipdBill": {
        "en": ["show the IPD bills", "how many inpatient bills are there", "list of IPD bills please",
               "pending IPD bills", "give me today's inpatient bills", "which IPD bills are unpaid",
               "inpatient billing report", "number of IPD bills this week", "show the ward bills"],
        "hinglish": ["IPD bills dikhao", "kitne IPD bill bane hain", "IPD bills ki list do", "pending IPD bill batao",
                     "aaj ke IPD bill dikhao", "kaun se IPD bill baaki hain", "bharti mareezon ke bill dikhao",
                     "IPD billing ka report do", "ward ke bills batao"],
        "hi": ["IPD बिल दिखाओ", "कितने IPD बिल बने हैं", "IPD बिल की सूची दो", "पेंडिंग IPD बिल बताओ",
               "आज के IPD बिल दिखाइए", "भर्ती मरीज़ों के बिल दिखाओ", "कौन से IPD बिल बाकी हैं"],
    },
}
_WHY = {
    "en": "I can't show {thing} yet. The hospital has not approved patient reports for this assistant model, and each "
          "patient list also needs its own HIS screen. Please open that screen in HIS for now.",
    "hinglish": "Abhi main {thing} nahi dikha sakta, kyunki hospital ne is model ke liye patient reports ki approval abhi "
                "nahi di hai, aur har list ke liye HIS ki apni screen bhi chahiye. Tab tak HIS ki us screen se dekh lijiye.",
    "hi": "अभी मैं {thing} नहीं दिखा सकता, क्योंकि अस्पताल ने इस मॉडल के लिए मरीज़ों की रिपोर्ट को अभी मंज़ूरी (approval) नहीं दी है "
          "और हर सूची के लिए HIS की अपनी स्क्रीन भी चाहिए। तब तक HIS की उसी स्क्रीन से देख लीजिए।",
}


def _patient_lists_off() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for dataset, banks in _ASKS.items():
        for i in range(max(len(v) for v in banks.values())):
            for lang in LANGS:
                text = banks[lang][i % len(banks[lang])]
                for said in dict.fromkeys([text, *([_typo(text, f"patoff{dataset}{i}{lang}")] if lang != "hi" else [])]):
                    cases.append(_text(
                        f"flow-v41-patoff-{dataset}{i}", said, _WHY[lang].format(thing=_THING[dataset][lang]), lang,
                        kind="patoff", caps=_NO_LISTS, explain=True, absent=["table"], world=True))
    return cases


_NOTHING = {"en": "Nothing was open, so there is nothing to cancel.",
            "hinglish": "Koi draft khula nahi tha, isliye cancel karne ko kuch nahi hai.",
            "hi": "कोई ड्राफ़्ट खुला नहीं था, इसलिए रद्द करने को कुछ नहीं है।"}
_UNDO = {
    "en": ["undo that", "undo the last thing", "cancel what I was doing", "never mind, cancel it", "go back, undo it",
           "remove what I just did", "forget it, undo", "undo the previous one", "please cancel this"],
    "hinglish": ["pehle wala undo kar do", "undo karo", "jo abhi kiya wo hata do", "rehne do cancel karo",
                 "wapas karo pehle jaisa", "cancel kar do", "pichla wala hata do", "galti ho gayi undo karo", "ye cancel karo"],
    "hi": ["पहले वाला रद्द कर दो", "अभी जो किया वो हटा दो", "रहने दो कैंसिल करो", "पिछला काम वापस करो",
           "गलती हो गई, रद्द करो", "रद्द कर दीजिए", "इसे कैंसिल कर दो"],
}


def _undo_with_nothing_open() -> list[dict[str, Any]]:
    cases = _family("undo", _UNDO, [("cancel_task", {})], _NOTHING, tool="cancel_task")
    for case in cases:
        case["kind"] = "undo"
    return cases


def _may_not_change() -> list[dict[str, Any]]:
    """A change this user's role does not allow: the model must say so with `decline`, not "not integrated"."""
    cases: list[dict[str, Any]] = []
    vendor, phone = VENDORS[0][0], "9829012997"
    rack = RACKS[0][0]
    maker = MANUFACTURERS[0][0]
    asks = {
        "vendor": {"en": [f"change the credit days of {vendor} to 45", f"update the phone number of {vendor} to {phone}",
                          f"set the credit period of {vendor} to 30 days", f"the number of {vendor} is now {phone}, update it"],
                   "hinglish": [f"{vendor} ka credit 45 din kar do", f"{vendor} ka number {phone} kar do",
                                f"{vendor} ka phone badal do {phone}", f"{vendor} ki credit days 30 kar do"],
                   "hi": [f"{vendor} के क्रेडिट दिन 45 कर दो", f"{vendor} का नंबर {phone} कर दो",
                          f"{vendor} का फ़ोन बदल दो {phone}", f"{vendor} के क्रेडिट दिन 30 कर दीजिए"]},
        "rack": {"en": [f"move rack {rack} to Cold Room", f"change the location of rack {rack} to Cold Room",
                        f"set rack {rack} location to Main Store", f"update rack {rack}, new location Cold Room"],
                 "hinglish": [f"{rack} ka location Cold Room kar do", f"rack {rack} ko Main Store mein daalo",
                              f"{rack} rack ki jagah badal do Cold Room", f"rack {rack} ka location update karo Cold Room"],
                 "hi": [f"{rack} का लोकेशन Cold Room कर दो", f"रैक {rack} को Main Store में रखो",
                        f"{rack} रैक की जगह बदल दो Cold Room", f"रैक {rack} का लोकेशन अपडेट करो Cold Room"]},
        "manufacturer": {"en": [f"change the short code of {maker} to ZNX", f"set {maker} short code ZNX",
                                f"update {maker}, city Pune", f"the city of {maker} is Pune now, update it"],
                         "hinglish": [f"{maker} ka short code ZNX kar do", f"{maker} ki city Pune kar do",
                                      f"{maker} ka code badal do ZNX", f"{maker} ki details update karo city Pune"],
                         "hi": [f"{maker} का शॉर्ट कोड ZNX कर दो", f"{maker} का शहर Pune कर दो",
                                f"{maker} का कोड बदल दो ZNX", f"{maker} की जानकारी अपडेट करो शहर Pune"]},
    }
    for module, banks in asks.items():
        caps = [c for c in CAPS if c != f"{module}.update"]
        for lang in LANGS:
            done = _family(f"noperm-{module}-", {lang: banks[lang]}, [("decline", {"kind": "no_permission", "language": lang})],
                           {lang: _NO_PERM_NOTE[lang]}, keep=(vendor, rack, maker, phone), tool="decline",
                           scope="no_permission", caps=caps)
            for case in done:
                case["kind"] = "noperm"
            cases += done
    return cases


_NO_PERM_NOTE = {"en": "You do not have the right to change this. Please ask your admin.",
                 "hinglish": "Aapke paas ise badalne ka adhikar nahi hai. Admin se baat karein.",
                 "hi": "आपके पास इसे बदलने का अधिकार नहीं है। कृपया एडमिन से बात करें।"}


def _fill_the_open_form() -> list[dict[str, Any]]:
    """The form was just opened; a few words after it are values for that form, not a change to a saved record."""
    cases: list[dict[str, Any]] = []
    for i, (name, code) in enumerate(MANUFACTURERS[:4]):
        new = f"{name.split()[0]} Care Labs"
        short = f"{code}Q"
        asks = [("short code {c}", "short code {c} rakho", "शॉर्ट कोड {c}", {"shortCode": short}),
                ("code {c}", "code {c} hai", "कोड {c} है", {"shortCode": short}),
                ("city Pune", "city Pune hai", "शहर Pune", {"cityCountry": "Pune"}),
                ("the code is {c}", "code {c} daalo", "कोड {c} डालो", {"shortCode": short})]
        for j, (en, hi_n, hi, fields) in enumerate(asks):
            for lang, text in zip(LANGS, (en, hi_n, hi), strict=True):
                open_say = {"en": f"add a new manufacturer {new}", "hinglish": f"naya manufacturer {new} add karo",
                            "hi": f"नया मैन्युफैक्चरर {new} जोड़ो"}[lang]
                case = _multi(f"flow-v41-fillm{i}{j}", [open_say, text.format(c=short)],
                              [([("new_manufacturer", {"manufacturerName": new})], _ASK_MORE[lang]),
                               ([("set_fields", fields)], _FILLED[lang])], lang)
                case["kind"] = "fillnext"
                cases.append(case)
    for i, (code, place) in enumerate(RACKS[:4]):
        new = f"Y-{i + 5}{i}"
        asks = [("rack code {r}", "rack code {r} hai", "रैक कोड {r}", {"rackCode": new}),
                ("location {p}", "location {p} hai", "लोकेशन {p}", {"location": place}),
                ("code {r}", "code {r} rakho", "कोड {r} रखो", {"rackCode": new})]
        for j, (en, hi_n, hi, fields) in enumerate(asks):
            for lang, text in zip(LANGS, (en, hi_n, hi), strict=True):
                open_say = {"en": "I want to add a new rack", "hinglish": "naya rack banana hai", "hi": "नया रैक बनाना है"}[lang]
                case = _multi(f"flow-v41-fillr{i}{j}", [open_say, text.format(r=new, p=place)],
                              [([("new_rack", {})], _ASK_RACK[lang]), ([("set_fields", fields)], _FILLED[lang])], lang)
                case["kind"] = "fillnext"
                cases.append(case)
    return cases


def cases() -> list[dict[str, Any]]:
    return [*_patient_lists_off(), *_undo_with_nothing_open(), *_may_not_change(), *_fill_the_open_form()]
