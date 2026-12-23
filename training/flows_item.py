"""Training conversations for adding an item from chat (Item Master), with the right call written beside each.

Why these exist: the first live try of `new_item` on the local model put the item name in Item Code, left Strength
out, took a user without the right for "not integrated" and read "item master kholo" as a report. The cases below
teach the correct call for those faults in English, Hinglish and Hindi, with the typing mistakes staff make, and
add requests that look like them but are NOT adding an item (stock, lists), so the model does not over-call new_item.

Rules these follow (the tests check them):
  - the name is exactly what the user wrote and goes to `name`, never to `code`;
  - strength is its own field only when the user says "strength";
  - lookups (sub group, salt, manufacturer, ...) are sent as names; HIS matches them, the model never sends ids;
  - made-up names only; the lookup names are the ones the made-up hospital in `tests/fake_his.py` has.
Every case is recorded through the real assistant (`training.build_flows`) and kept only when the eval checks pass.
"""

from typing import Any

from app.agents.guard import _REFUSALS
from app.forms.matching import normalise
from app.orchestration.orchestrator import OPEN_PHRASES
from training.flows import _FILLED, _OPENED, _case, _each

# brand-like names that belong to no real product
ITEM_NAMES = [
    "Zorvex Tablet", "Calmora Syrup", "Nuvexa Capsule", "Pyrolen Injection", "Oraxil Drops", "Medibrix Tablet",
    "Lumocet Ointment", "Dexaplin Syrup", "Fenoral Tablet", "Kelvora Capsule", "Tavlex 250 mg Tablet",
    "Brevion Test Tablet 500 mg",
]
_PLAIN = [n.split()[0] for n in ITEM_NAMES]  # the same brands without a form, for the strength cases
_HSN = ["30049099", "30049011", "30045090", "30039090", "30042019"]
_GST = ["5", "12", "18"]
_CODES = ["ZV01", "CL02", "NX03", "PY04", "OR05", "MB06", "LM07", "DX08"]
_REPORT_ITEMS = ["Amoxicillin", "Cetirizine", "Pantoprazole", "Ondansetron", "Metformin", "Azithromycin"]
# names the made-up hospital's lists hold (tests/fake_his.py ITEM_LOOKUPS): (sub group, sub-sub group, id values)
_SETS = [
    {"subGroup": "Tablets", "subSubGroup": "Analgesic", "manufacturer": "Cipla"},
    {"subGroup": "Tablets", "subSubGroup": "Antibiotic", "manufacturer": "Sun Pharma"},
    {"subGroup": "Syrups", "subSubGroup": "Cough", "manufacturer": "Cipla"},
]
_IDS = {"subCategoryId": {"Tablets": "11", "Syrups": "12"},
        "subSubCategoryId": {"Analgesic": "111", "Antibiotic": "112", "Cough": "121"},
        "manufacturerId": {"Cipla": "21", "Sun Pharma": "22"},
        "dosageFormId": {"Tablet": "41", "Capsule": "42"}, "purchaseUnitId": {"Strip": "51", "Box": "52"}}

_ASK_REST = {
    "en": "I filled the name. Please tell me the salt / generic name, sub group, manufacturer, dosage form and "
          "purchase unit. Nothing is saved yet.",
    "hinglish": "Naam bhar diya hai. Ab salt / generic name, sub group, manufacturer, dosage form aur purchase unit "
                "batayein. Abhi kuch save nahi hua.",
    "hi": "नाम भर दिया है। अब सॉल्ट / जेनेरिक नाम, सब ग्रुप, मैन्युफैक्चरर, डोज़ेज फ़ॉर्म और परचेज़ यूनिट बताइए। "
          "अभी कुछ सेव नहीं हुआ।",
}
_ASK_NAME = {"en": "Sure. What is the item name?", "hinglish": "Zaroor. Item ka naam kya hai?",
             "hi": "ज़रूर। आइटम का नाम क्या है?"}
_ASK_ITEM = {"en": "Which item? Tell me its name and I will check the stock.",
             "hinglish": "Kis item ka stock dekhna hai? Naam batao, main dikha dunga.",
             "hi": "कौन सा आइटम? नाम बताइए, मैं स्टॉक देख लूँगा।"}
_STOCK = {"en": "Here is the stock.", "hinglish": "Stock neeche hai.", "hi": "स्टॉक नीचे है।"}
_LIST_ON_SCREEN = {
    "en": "I can't list every item in chat. Item Master is opening: use View Items there.",
    "hinglish": "Saare items ki list chat mein nahi dikha sakta. Item Master khul raha hai, wahan View Items dabayein.",
    "hi": "सभी आइटम की सूची चैट में नहीं दिखा सकता। आइटम मास्टर खुल रहा है, वहाँ View Items दबाइए।",
}
_YES_NO = {"Yes": ("yes", "haan", "हाँ"), "No": ("no", "nahi", "नहीं")}


def _text(sid: str, turn: str, reply: str, lang: str, **expect: Any) -> dict[str, Any]:
    """A turn answered in words, with no tool call."""
    case = _case(sid, [turn], [[]], reply, lang, **expect)
    case["steps"] = [[reply]]
    return case


def _name_only() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for i, name in enumerate(ITEM_NAMES):
        cases += _each(
            f"flow-item-n{i}",
            {"en": [f"add a new item {name}", f"please create the item {name} in item master"],
             "hinglish": [f"naya item add karo {name}", f"{name} item master me jodo", f"nya itam {name} add kro"],
             "hi": [f"नया आइटम जोड़ो {name}", f"आइटम मास्टर में {name} जोड़ दो"]},
            [("new_item", {"name": name})], _ASK_REST, tool="new_item", fields={"name": name}, kind="name",
        )
    return cases


def _nameless() -> list[dict[str, Any]]:
    """The words of the request are not a name: open the form empty, ask, then take the name."""
    openers = {
        "en": ["add a new item", "I want to add an item", "create new medicine"],
        "hinglish": ["naya item banana hai", "nayi dawa add karo", "item master mein naya item daalna hai"],
        "hi": ["नया आइटम बनाना है", "नई दवा जोड़नी है"],
    }
    said = {"en": "its name is {n}", "hinglish": "naam {n} hai", "hi": "नाम {n} है"}
    cases: list[dict[str, Any]] = []
    for lang, texts in openers.items():
        for i, text in enumerate(texts):
            name = ITEM_NAMES[(i + len(lang)) % len(ITEM_NAMES)]
            cases.append(_case(
                f"flow-item-nm{lang}{i}", [text], [[("new_item", {})]], _ASK_NAME[lang], lang,
                tool="new_item", fields={"name": None}, kind="nameless",
            ))
            cases.append(_case(
                f"flow-item-nt{lang}{i}", [text, said[lang].format(n=name)],
                [[("new_item", {})], [("set_fields", {"name": name})]], _FILLED[lang], lang,
                tool="set_fields", fields={"name": name}, kind="nameless",
            ))
    return cases


def _with_hsn_and_gst() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for i, name in enumerate(ITEM_NAMES[:10]):
        hsn, gst = _HSN[i % len(_HSN)], _GST[i % len(_GST)]
        cases += _each(
            f"flow-item-h{i}",
            {"en": [f"add item {name}, HSN {hsn}, GST {gst}%", f"new item {name} hsn code {hsn} gst {gst} percent"],
             "hinglish": [f"naya item {name} HSN {hsn} GST {gst}% add karo", f"{name} item banao hsn {hsn} aur gst {gst} per",
                          f"item add kro {name} hsn:{hsn} gst {gst}"],
             "hi": [f"नया आइटम {name}, HSN {hsn}, GST {gst}% जोड़ो"]},
            [("new_item", {"name": name, "hsnCode": hsn, "gstPer": gst})], _FILLED,
            tool="new_item", fields={"name": name, "hsnCode": hsn, "gstPer": gst}, kind="hsn",
        )
    return cases


def _with_strength_salt_expiry() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    strengths = ["250 mg", "500 mg", "100 mg/5 ml", "650 mg"]
    salts = [("Paracetamol", "31"), ("Amoxicillin", "32")]
    for i, name in enumerate(_PLAIN[:10]):
        strength, (salt, salt_id) = strengths[i % len(strengths)], salts[i % len(salts)]
        answer = "Yes" if i % 2 == 0 else "No"
        en, hg, hi = _YES_NO[answer]
        cases += _each(
            f"flow-item-d{i}",
            {"en": [f"add item {name}, strength {strength}, salt {salt}, expiry tracking {en}"],
             "hinglish": [f"naya item {name}, strength {strength}, salt {salt}, expiry tracking {hg}",
                          f"{name} add karo strenth {strength} salt {salt} expirable {hg}"],
             "hi": [f"नया आइटम {name}, ताकत {strength}, salt {salt}, एक्सपायरी ट्रैकिंग {hi}"]},
            [("new_item", {"name": name, "strength": strength, "salt": salt, "expirable": answer})], _FILLED,
            tool="new_item", kind="detail",
            fields={"name": name, "strength": strength, "descriptionId": salt_id, "expirable": "1" if answer == "Yes" else "0"},
        )
    return cases


def _medicine_words() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for i, name in enumerate(ITEM_NAMES[:8]):
        cases += _each(
            f"flow-item-m{i}",
            {"en": [f"add a new medicine {name}", f"new medicine {name} in the medicine master"],
             "hinglish": [f"naya medicine add karo {name}", f"dawa master mein {name} jodo", f"medicine master mein {name} add kro"],
             "hi": [f"नई दवा जोड़ो {name}", f"दवा मास्टर में {name} जोड़ो"]},
            [("new_item", {"name": name})], _ASK_REST, tool="new_item", fields={"name": name}, kind="medicine",
        )
    return cases


def _with_item_code() -> list[dict[str, Any]]:
    """The name and the code are two things: a request that says "code" must not turn the name into the code."""
    cases: list[dict[str, Any]] = []
    for i, code in enumerate(_CODES):
        name = ITEM_NAMES[(i + 2) % len(ITEM_NAMES)]
        cases += _each(
            f"flow-item-c{i}",
            {"en": [f"add item {name} with item code {code}"],
             "hinglish": [f"naya item {name}, item code {code}", f"item ka naam {name} hai, code {code}"],
             "hi": [f"नया आइटम {name}, आइटम कोड {code}"]},
            [("new_item", {"name": name, "code": code})], _FILLED,
            tool="new_item", fields={"name": name, "code": code}, kind="code",
        )
    return cases


def _with_lists() -> list[dict[str, Any]]:
    """Names of group, manufacturer, dosage form and unit: HIS turns them into ids, and a child needs its parent."""
    cases: list[dict[str, Any]] = []
    for i, name in enumerate(ITEM_NAMES[:9]):
        pick = _SETS[i % len(_SETS)]
        sub, subsub, maker = pick["subGroup"], pick["subSubGroup"], pick["manufacturer"]
        form, unit = ("Tablet", "Strip") if i % 2 == 0 else ("Capsule", "Box")
        if i % 3 == 0:
            call = {"name": name, **pick}
            says = {"en": [f"add item {name}, sub group {sub}, sub-sub group {subsub}, manufacturer {maker}"],
                    "hinglish": [f"naya item {name}, sub group {sub}, sub sub group {subsub}, company {maker}"],
                    "hi": [f"नया आइटम {name}, सब ग्रुप {sub}, सब-सब ग्रुप {subsub}, कंपनी {maker}"]}
            want = {"name": name, "subCategoryId": _IDS["subCategoryId"][sub],
                    "subSubCategoryId": _IDS["subSubCategoryId"][subsub], "manufacturerId": _IDS["manufacturerId"][maker]}
        elif i % 3 == 1:
            call = {"name": name, "subGroup": sub, "subSubGroup": subsub, "dosageForm": form, "purchaseUnit": unit}
            says = {"en": [f"new item {name}, sub group {sub}, sub-sub group {subsub}, dosage form {form}, purchase unit {unit}"],
                    "hinglish": [f"{name} add karo, sub group {sub}, sub sub group {subsub}, dosage form {form}, unit {unit}"],
                    "hi": [f"नया आइटम {name}, सब ग्रुप {sub}, सब-सब ग्रुप {subsub}, डोज़ेज फ़ॉर्म {form}, यूनिट {unit}"]}
            want = {"name": name, "subCategoryId": _IDS["subCategoryId"][sub],
                    "subSubCategoryId": _IDS["subSubCategoryId"][subsub], "dosageFormId": _IDS["dosageFormId"][form],
                    "purchaseUnitId": _IDS["purchaseUnitId"][unit]}
        else:
            call = {"name": name, "manufacturer": maker, "dosageForm": form, "purchaseUnit": unit,
                    "drugSchedule": "H1", "packing": "10"}
            says = {"en": [f"add item {name}, manufacturer {maker}, dosage form {form}, unit {unit}, drug schedule H1, packing 10"],
                    "hinglish": [f"naya item {name}, company {maker}, dosage form {form}, unit {unit}, drug schedule H1, packing 10"],
                    "hi": [f"नया आइटम {name}, कंपनी {maker}, डोज़ेज फ़ॉर्म {form}, यूनिट {unit}, ड्रग शेड्यूल H1, पैकिंग 10"]}
            want = {"name": name, "manufacturerId": _IDS["manufacturerId"][maker],
                    "dosageFormId": _IDS["dosageFormId"][form], "purchaseUnitId": _IDS["purchaseUnitId"][unit],
                    "drugSchedule": "H1", "packing": "10"}
        cases += _each(f"flow-item-l{i}", says, [("new_item", call)], _FILLED, tool="new_item", fields=want, kind="lookups")
    return cases


def _next_detail() -> list[dict[str, Any]]:
    """After the name, the user gives one more detail: set_fields, and the name stays."""
    follow = [
        ("salt", {"salt": "Paracetamol"}, {"descriptionId": "31"},
         {"en": "salt is Paracetamol", "hinglish": "salt paracetamol hai", "hi": "सॉल्ट Paracetamol है"}),
        ("exp", {"expirable": "No"}, {"expirable": "0"},
         {"en": "no expiry tracking", "hinglish": "expiry tracking nahi chahiye", "hi": "एक्सपायरी ट्रैकिंग नहीं चाहिए"}),
        ("cold", {"isColdChain": "Yes"}, {"isColdChain": "1"},
         {"en": "cold chain yes", "hinglish": "cold chain haan", "hi": "कोल्ड चेन हाँ"}),
        ("str", {"strength": "500 mg"}, {"strength": "500 mg"},
         {"en": "strength 500 mg", "hinglish": "strength 500 mg hai", "hi": "स्ट्रेंथ 500 mg"}),
        ("maker", {"manufacturer": "Cipla"}, {"manufacturerId": "21"},
         {"en": "manufacturer is Cipla", "hinglish": "company Cipla hai", "hi": "मैन्युफैक्चरर Cipla है"}),
        ("gst", {"gstPer": "12"}, {"gstPer": "12"},
         {"en": "GST 12", "hinglish": "gst 12 percent", "hi": "जीएसटी 12"}),
    ]
    first = {"en": "add a new item {n}", "hinglish": "naya item add karo {n}", "hi": "नया आइटम जोड़ो {n}"}
    cases: list[dict[str, Any]] = []
    for j, (key, call, want, says) in enumerate(follow):
        for k in range(5):
            name = ITEM_NAMES[(j * 5 + k) % len(ITEM_NAMES)]
            for lang in ("en", "hinglish", "hi"):
                cases.append(_case(
                    f"flow-item-f{key}{k}", [first[lang].format(n=name), says[lang]],
                    [[("new_item", {"name": name})], [("set_fields", call)]], _FILLED[lang], lang,
                    tool="set_fields", fields={"name": name, **want}, kind="followup",
                ))
    return cases


def _not_allowed() -> list[dict[str, Any]]:
    """No right to add items: decline "no_permission" (not "not integrated", not a try at the form)."""
    asks = {
        "en": ["add a new item {n}", "please add the medicine {n} in item master", "I want to open the item master"],
        "hinglish": ["naya item add karo {n}", "{n} item master me jodo", "item master kholo bhai", "item master open karo"],
        "hi": ["नया आइटम जोड़ो {n}", "आइटम मास्टर खोलो"],
    }
    rights = [["vendor.read", "purchaseOrder.read"], ["item.read", "vendor.read"], ["lowStock.read", "itemStock.read"]]
    cases: list[dict[str, Any]] = []
    for lang, texts in asks.items():
        for i, text in enumerate(texts):
            for j, caps in enumerate(rights):
                # reading the item screen is a right of its own: a user who has it may open it, so skip that pair
                opens = "open" in text or "kholo" in text or "खोलो" in text
                if opens and "item.read" in caps:
                    continue
                name = ITEM_NAMES[(i + j) % len(ITEM_NAMES)]
                cases.append(_case(
                    f"flow-item-x{lang}{i}{j}", [text.format(n=name)],
                    [[("decline", {"kind": "no_permission", "language": lang})]], _REFUSALS["no_permission"][lang], lang,
                    tool="decline", scope="no_permission", caps=caps, kind="denied",
                ))
    return cases


def _opens() -> list[dict[str, Any]]:
    """Going to the screen by its name, with typing mistakes: one open call, never a report."""
    clean = ["item master", "medicine master", "store item master"]
    typos = ["item mastr", "itm master", "item masster", "medicin master"]
    cases: list[dict[str, Any]] = []
    for i, word in enumerate(clean + typos):
        says = {"en": [f"open {word}", f"take me to the {word} screen"],
                "hinglish": [f"{word} khol do", f"{word} page kholo", f"{word} open kro"],
                "hi": ["आइटम मास्टर खोलो", "दवा मास्टर स्क्रीन खोलिए"]}
        if i:  # the Hindi pair does not change with the English words: teach it once
            says["hi"] = []
        # code opens these exact phrases before any model runs (item.json openPhrases): nothing to learn there
        says = {lang: [t for t in texts if normalise(t) not in OPEN_PHRASES] for lang, texts in says.items()}
        cases += _each(
            f"flow-item-o{i}", says, [("open_item_screen", {})], {k: v.format(title="Item Master") for k, v in _OPENED.items()},
            tool="open_item_screen", navigate=True, kind="open",
        )
    return cases


def _not_adding() -> list[dict[str, Any]]:
    """Words like "item" and "stock" that are NOT a request to add one."""
    cases: list[dict[str, Any]] = []
    for i, item in enumerate(_REPORT_ITEMS):
        stock = {"dataset": "itemStock", "filters": [{"field": "item", "op": "contains", "value": item}]}
        cases += _each(
            f"flow-item-r{i}",
            {"en": [f"how much {item} stock do we have?", f"check the stock of {item}"],
             "hinglish": [f"{item} ka stock kitna hai", f"{item} ka stock batao", f"{item} item ka stok kitna bacha hai"],
             "hi": [f"{item} का स्टॉक कितना है"]},
            [("run_report", stock)], _STOCK, tool="run_report", kind="report",
        )
    cases += _each(
        "flow-item-rlow",
        {"en": ["show the items running low", "which items are below reorder level"],
         "hinglish": ["kaunse items kam pad rahe hain", "low stock items dikhao"], "hi": ["कौन से आइटम कम पड़ रहे हैं"]},
        [("run_report", {"dataset": "lowStock"})], _STOCK, tool="run_report", kind="report",
    )
    cases += _each(
        "flow-item-ls",
        {"en": ["show me the item list", "list all items"], "hinglish": ["item list dikhao", "saare items ki list dikhao"],
         "hi": ["सभी आइटम की सूची दिखाओ"]},
        [("open_item_screen", {})], _LIST_ON_SCREEN, tool="open_item_screen", navigate=True, kind="list",
    )
    unnamed = {
        "en": ["what is the stock of this item?", "how many of this item are left", "check stock for that item"],
        "hinglish": ["is item ka stock kitna hai", "ye item kitna bacha hai", "us item ka stock batao"],
        "hi": ["इस आइटम का स्टॉक कितना है", "यह आइटम कितना बचा है"],
    }
    for lang, texts in unnamed.items():
        for i, text in enumerate(texts):
            cases.append(_text(f"flow-item-q{lang}{i}", text, _ASK_ITEM[lang], lang, kind="ask",
                               reply_has="item" if lang != "hi" else "आइटम", absent=["table", "form_progress"]))
    return cases


def cases() -> list[dict[str, Any]]:
    return [*_name_only(), *_nameless(), *_with_hsn_and_gst(), *_with_strength_salt_expiry(), *_medicine_words(),
            *_with_item_code(), *_with_lists(), *_next_detail(), *_not_allowed(), *_opens(), *_not_adding()]
