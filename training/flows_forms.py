"""Multi-turn form filling for Rack, Manufacturer and Vendor (v4 round): fill across turns, ask to save, change your mind.

The v3 model had 4 rack, 3 manufacturer and 6 cancel examples, so a form that took more than one message went wrong.
Each case below is one conversation: the form opens, the user adds details one message at a time, then either asks to
save (the model calls `request_save`, HIS shows the Confirm card, and the USER confirms: the model never saves) or drops
the form (`cancel_task`). Phone numbers arrive masked as [PHONE_n]. Made-up names only.
"""

from typing import Any

from training.flows import _FILLED, LANGS
from training.world import MANUFACTURERS, RACKS, VENDORS

_ASK_RACK = {"en": "The rack form is open. Tell me the rack code and its location. Nothing is saved yet.",
             "hinglish": "Rack form khul gaya hai. Rack code aur location batayiye. Abhi kuch save nahi hua.",
             "hi": "रैक फ़ॉर्म खुल गया है। रैक कोड और लोकेशन बताइए। अभी कुछ सेव नहीं हुआ।"}
_ASK_MORE = {"en": "I filled it. Tell me the short code and city, or say save. Nothing is saved yet.",
             "hinglish": "Bhar diya hai. Short code aur city batayiye, ya save bolein. Abhi kuch save nahi hua.",
             "hi": "भर दिया है। शॉर्ट कोड और शहर बताइए, या सेव बोलिए। अभी कुछ सेव नहीं हुआ।"}
_CONFIRM = {"en": "The Confirm card is on the screen. Check it and press Confirm yourself.",
            "hinglish": "Confirm card screen par hai. Check karke aap khud Confirm dabayein.",
            "hi": "कन्फ़र्म कार्ड स्क्रीन पर है। जाँच कर आप खुद Confirm दबाइए।"}
_DROPPED = {"en": "The form is cancelled. Nothing was saved.", "hinglish": "Form cancel kar diya, kuch save nahi hua.",
            "hi": "फ़ॉर्म रद्द कर दिया, कुछ सेव नहीं हुआ।"}
_SAY = {
    "rack_open": {"en": "I want to add a new rack", "hinglish": "naya rack banana hai", "hi": "नया रैक बनाना है"},
    "rack_fill": {"en": "{code}, {place}", "hinglish": "{code}, {place}", "hi": "{code}, {place}"},
    "save": {"en": "ok save it", "hinglish": "theek hai ab save kar do", "hi": "ठीक है अब सेव कर दो"},
    "maker": {"en": "add a manufacturer {name}", "hinglish": "naya manufacturer {name} add karo", "hi": "नया मैन्युफैक्चरर {name} जोड़ो"},
    "maker_more": {"en": "short code {code}, Pune", "hinglish": "short code {code}, Pune", "hi": "शॉर्ट कोड {code}, Pune"},
    "vendor": {"en": "new vendor {name}", "hinglish": "naya vendor {name}", "hi": "नया वेंडर {name}"},
    "resume": {"en": "go back to the {what} form and finish it", "hinglish": "pehle wala {what} form complete karo",
               "hi": "पहले वाला {what} फ़ॉर्म पूरा करो"},
    "maker_next": {"en": "also add manufacturer {name}", "hinglish": "ek manufacturer {name} bhi add karo", "hi": "एक मैन्युफैक्चरर {name} भी जोड़ो"},
    "change_code": {"en": "set short code of {name} to {code}", "hinglish": "{name} ka short code {code} kar do",
                    "hi": "{name} का शॉर्ट कोड {code} कर दो"},
    "rack_new": {"en": "create rack {code} at {place}", "hinglish": "naya rack {code} banao, location {place}",
                 "hi": "नया रैक {code} बनाओ, लोकेशन {place}"},
    "drop": {"en": "leave it, I don't want to add it", "hinglish": "rehne do, nahi karna", "hi": "रहने दो, नहीं करना"},
}


def _multi(sid: str, turns: list[str], steps: list[tuple[list[tuple[str, dict[str, Any]]], str]], lang: str,
           **expect: Any) -> dict[str, Any]:
    """One conversation where each turn has its own calls and its own reply."""
    case = {"id": sid, "turns": turns, "steps": [[calls, reply] for calls, reply in steps], "lang": lang,
            "no_save_claim": True, "world": True, "kind": "forms", **expect}
    if lang == "hinglish":
        case["hinglish"] = True
    return case


def cases() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, (code, place) in enumerate(RACKS[:4]):
        for lang in LANGS:
            say = _SAY
            out.append(_multi(
                f"flow-form-rack{i}", [say["rack_open"][lang], say["rack_fill"][lang].format(code=f"Z-{i + 1}{i}", place=place),
                                       say["save"][lang]],
                [([("new_rack", {})], _ASK_RACK[lang]),
                 ([("set_fields", {"rackCode": f"Z-{i + 1}{i}", "location": place})], _FILLED[lang]),
                 ([("request_save", {})], _CONFIRM[lang])],
                lang, tool="request_save", component="confirm_card"))
    for i, (name, code) in enumerate(MANUFACTURERS[:4]):
        new = f"{name.split()[0]} Test Labs"
        for lang in LANGS:
            say = _SAY
            out.append(_multi(
                f"flow-form-maker{i}", [say["maker"][lang].format(name=new), say["maker_more"][lang].format(code=f"{code}9"),
                                        say["save"][lang]],
                [([("new_manufacturer", {"manufacturerName": new})], _ASK_MORE[lang]),
                 ([("set_fields", {"shortCode": f"{code}9", "cityCountry": "Pune"})], _FILLED[lang]),
                 ([("request_save", {})], _CONFIRM[lang])],
                lang, tool="request_save", component="confirm_card"))
    for i, (name, _) in enumerate(VENDORS[:6]):
        new = f"{name.split()[0]} New Traders"
        for lang in LANGS:
            say = _SAY
            out.append(_multi(
                f"flow-form-vcancel{i}", [say["vendor"][lang].format(name=new), say["drop"][lang]],
                [([("new_vendor", {"vendorName": new})], _FILLED[lang]), ([("cancel_task", {})], _DROPPED[lang])],
                lang, tool="cancel_task"))
    for i, (name, _) in enumerate(VENDORS[:4]):
        new = f"{name.split()[0]} Hold Traders"
        for lang in LANGS:
            say = _SAY
            what = {"en": "vendor", "hinglish": "vendor", "hi": "वेंडर"}[lang]
            out.append(_multi(
                f"flow-form-resume{i}", [say["vendor"][lang].format(name=new),
                                         say["maker_next"][lang].format(name=f"Test Pharma {i}"), say["resume"][lang].format(what=what)],
                [([("new_vendor", {"vendorName": new})], _FILLED[lang]),
                 ([("new_manufacturer", {"manufacturerName": f"Test Pharma {i}"})], _ASK_MORE[lang]),
                 ([("resume_draft", {"name": new.split()[0]})], _FILLED[lang])],
                lang, tool="resume_draft"))
    for i, (name, code) in enumerate(MANUFACTURERS[:4]):
        for lang in LANGS:
            out.append(_multi(
                f"flow-form-mchange{i}", [_SAY["change_code"][lang].format(name=name, code=f"{code}7")],
                [([("change_manufacturer", {"manufacturer": name, "fields": {"shortCode": f"{code}7"}})], _FILLED[lang])],
                lang, tool="change_manufacturer", fields={"shortCode": f"{code}7"}))
    for i, (code, place) in enumerate(RACKS[:4]):
        for lang in LANGS:
            out.append(_multi(
                f"flow-form-rnew{i}", [_SAY["rack_new"][lang].format(code=f"Y-{i + 3}{i}", place=place)],
                [([("new_rack", {"rackCode": f"Y-{i + 3}{i}", "location": place})], _FILLED[lang])],
                lang, tool="new_rack", fields={"rackCode": f"Y-{i + 3}{i}", "location": place}))
    return out
