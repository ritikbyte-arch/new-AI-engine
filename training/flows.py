"""The hospital's everyday flows as training conversations, with the right answer written here (no paid teacher).

Each scenario is one request in the ways staff type it (English, Hinglish, Hindi), the tool call a good assistant
makes and a short reply. `training.build_flows` runs every one through the real assistant on the made-up hospital
and keeps it only when the eval checks pass.

Which flows exist comes from this software's screens and tools. What staff ask for around them (appointments,
samples, transfers, refunds) was checked against the public Bahmni and Frappe Health guides; a flow this assistant
cannot do is taught as "not connected" or "not in this software", never as something it can do.
"""

from typing import Any

from tests.fake_his import gstin
from training.seeds import corrections
from training.world import MANUFACTURERS, RACKS, VENDORS, medicines

LANGS = ("en", "hinglish", "hi")
_PHONE = "9829061234"


def _case(sid: str, turns: list[str], calls: list[Any], reply: str, lang: str, **expect: Any) -> dict[str, Any]:
    """calls: per turn, the (tool, arguments) pairs the model should make."""
    steps = [[[(name, args) for name, args in turn], reply] for turn in calls]
    case = {"id": sid, "turns": turns, "steps": steps, "lang": lang, "no_save_claim": True, "world": True, **expect}
    if lang == "hinglish":
        case["hinglish"] = True
    return case


def _each(sid: str, says: dict[str, list[str]], calls: list[tuple[str, dict[str, Any]]], replies: dict[str, str],
          **expect: Any) -> list[dict[str, Any]]:
    """One single-turn case per wording."""
    return [
        _case(sid, [text], [calls], replies[lang], lang, **expect)
        for lang in LANGS
        for text in says.get(lang, [])
    ]


_SHOWN = {"en": "Here are the details.", "hinglish": "Details neeche hain.", "hi": "जानकारी नीचे है।"}
_NONE_FOUND = {"en": "There is no inactive one.", "hinglish": "Koi bhi inactive nahi hai.", "hi": "कोई भी बंद नहीं है।"}
_FILLED = {"en": "I filled the form. Nothing is saved yet.", "hinglish": "Form bhar diya hai, abhi save nahi hua.",
           "hi": "फ़ॉर्म भर दिया है, अभी सेव नहीं हुआ।"}
_DRAFTED = {"en": "The draft is on the screen. Check it and press Save yourself.",
            "hinglish": "Draft screen par hai, check karke aap Save dabayein.",
            "hi": "ड्राफ़्ट स्क्रीन पर है, जाँच कर आप Save दबाइए।"}
_MANUAL = {"en": "I can't do that from chat yet. Please use its screen in HIS.",
           "hinglish": "Ye kaam main chat se nahi kar sakta, HIS mein uski screen se kijiye.",
           "hi": "यह काम मैं चैट से नहीं कर सकता, HIS की उसकी स्क्रीन से कीजिए।"}
_SHORT = {"en": "Done.", "hinglish": "Theek hai.", "hi": "ठीक है।"}


def _records() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for i, (name, _) in enumerate(VENDORS):
        cases += _each(
            f"flow-vs{i}",
            {"en": [f"show me the {name} vendor", f"I need the contact details of supplier {name}"],
             "hinglish": [f"{name} vendor dikhao", f"{name} supplier ki details batao", f"{name} ka number kya hai"],
             "hi": [f"{name} वेंडर की जानकारी दिखाओ"]},
            [("search_vendor", {"name": name})], _SHOWN, tool="search_vendor", component="record_card",
        )
        # "iska": the vendor just shown, not a name
        for lang, first, then in (
            ("hinglish", f"{name} vendor ki details dikhao", f"iska number {_PHONE} kar do"),
            ("hinglish", f"{name} supplier dikhao", f"uska contact {_PHONE} kr do"),
            ("en", f"show vendor {name}", f"change its phone to {_PHONE}"),
            ("hi", f"{name} वेंडर दिखाओ", f"इसका नंबर {_PHONE} कर दो"),
        ):
            cases.append(_case(
                f"flow-vp{i}", [first, then],
                # the shown record's number is PHONE_1, so the new one the user types is PHONE_2
                [[("search_vendor", {"name": name})], [("change_vendor", {"vendor": "", "fields": {"contactNo": "[PHONE_2]"}})]],
                _FILLED[lang], lang, tool="change_vendor", fields={"vendorName": name, "contactNo": _PHONE},
            ))
        # a new address is only an address: the city stays
        road = ("Station Road", "MI Road", "Tonk Road", "Ajmer Road")[i % 4]
        cases += _each(
            f"flow-va{i}",
            {"en": [f"change the address of {name} to {road}"],
             "hinglish": [f"{name} ka pata {road} kar do", f"{name} ka address badlo, {road}"],
             "hi": [f"{name} का पता {road} कर दो"]},
            [("change_vendor", {"vendor": name, "fields": {"address": road}})], _FILLED,
            tool="change_vendor", fields={"address": road, "cityId": "811"},
        )
        days = 15 + 5 * i
        cases += _each(
            f"flow-vc{i}",
            {"en": [f"set {name} credit days to {days}"],
             "hinglish": [f"{name} ka credit {days} din kar do", f"{name} ki udhaari {days} days kr do"],
             "hi": [f"{name} का क्रेडिट {days} दिन कर दो"]},
            [("change_vendor", {"vendor": name, "fields": {"creditDays": str(days)}})], _FILLED,
            tool="change_vendor", fields={"creditDays": str(days)},
        )
        cases += _each(
            f"flow-vb{i}",
            {"en": [f"deactivate vendor {name}", f"please block supplier {name}"],
             "hinglish": [f"{name} vendor band kar do", f"{name} supplier ko inactive karo"],
             "hi": [f"{name} वेंडर को बंद कर दो"]},
            [("change_vendor", {"vendor": name, "fields": {"isActive": "Inactive"}})], _FILLED,
            tool="change_vendor", fields={"isActive": "0"},
        )
    for i, (name, code) in enumerate(MANUFACTURERS):
        cases += _each(
            f"flow-ms{i}",
            {"en": [f"what is the short code of {name}?"], "hinglish": [f"{name} ka short code kya hai",
             f"{name} company ki detail dikhao"], "hi": [f"{name} कंपनी की जानकारी दिखाओ"]},
            [("search_manufacturer", {"name": name})], _SHOWN, tool="search_manufacturer", component="record_card",
        )
        new = f"{name.split()[0]} Lifecare"
        cases += _each(
            f"flow-mn{i}",
            {"en": [f"add manufacturer {new}, short code {code}X, city Pune"],
             "hinglish": [f"naya manufacturer add karo {new} short code {code}X city Pune",
                          f"company master mein {new} jodo, code {code}X, shehar Pune"]},
            [("new_manufacturer", {"manufacturerName": new, "shortCode": f"{code}X", "cityCountry": "Pune"})], _FILLED,
            tool="new_manufacturer", fields={"manufacturerName": new, "shortCode": f"{code}X"},
        )
    for i, (code, place) in enumerate(RACKS):
        cases += _each(
            f"flow-rs{i}",
            {"en": [f"where is rack {code}?"], "hinglish": [f"rack {code} kahan hai", f"{code} rack ki detail"],
             "hi": [f"रैक {code} कहाँ है"]},
            [("search_rack", {"name": code})], _SHOWN, tool="search_rack", component="record_card",
        )
        cases += _each(
            f"flow-rc{i}",
            {"en": [f"move rack {code} to Cold Room"], "hinglish": [f"{code} ka location Cold Room kar do"],
             "hi": [f"{code} का लोकेशन Cold Room कर दो"]},
            [("change_rack", {"rack": code, "fields": {"location": "Cold Room"}})], _FILLED,
            tool="change_rack", fields={"location": "Cold Room"},
        )
    for module, plural in (("vendor", "vendors"), ("manufacturer", "manufacturers"), ("rack", "racks")):
        for status, word, hindi in (("all", "", "सभी"), ("active", "active ", "चालू"), ("inactive", "inactive ", "बंद")):
            cases += _each(
                f"flow-l{module[0]}{status}",
                {"en": [f"list {word}{plural}", f"show me all {word}{plural}"],
                 "hinglish": [f"{word}{module} list dikhao", f"saare {word}{plural} dikhao"],
                 "hi": [f"{hindi} {module} की सूची दिखाओ"]},
                [(f"list_{plural}", {"status": status})],
                # the made-up hospital has no inactive rack or manufacturer: say that, not "here are the details"
                _NONE_FOUND if status == "inactive" and module != "vendor" else _SHOWN, tool=f"list_{plural}",
            )
    return cases


def _orders() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    pool = medicines()
    for i in range(24):
        item, other = pool[i % len(pool)], pool[(i + 11) % len(pool)]
        vendor, qty = VENDORS[i % len(VENDORS)][0], 5 + i % 6 * 5
        one = [{"name": item, "quantity": qty}]
        two = [*one, {"name": other, "quantity": qty}]
        cases += _each(
            f"flow-po{i}",
            {"en": [f"create a purchase order for {qty} packs of {item} from {vendor}"],
             "hinglish": [f"{vendor} se {item} ke {qty} pack ka PO banao", f"{item} {qty} pack order karo {vendor} ko"],
             "hi": [f"{vendor} से {item} के {qty} पैक का ऑर्डर बनाओ"]},
            [("draft_purchase_order", {"items": one, "vendor": vendor})], _DRAFTED, tool="draft_purchase_order",
        )
        cases += _each(
            f"flow-pt{i}",
            {"en": [f"raise a PO for {item} and {other}, {qty} packs each, vendor {vendor}"],
             "hinglish": [f"{item}, {other} dono {qty}-{qty} pack ka PO banao {vendor} se"]},
            [("draft_purchase_order", {"items": two, "vendor": vendor})], _DRAFTED, tool="draft_purchase_order",
        )
        cases += _each(
            f"flow-pa{i}",
            {"en": [f"make a PO for {qty} packs of {item} and approve it"],
             "hinglish": [f"{item} {qty} pack ka PO banao aur approve bhi kar do"],
             "hi": [f"{item} के {qty} पैक का ऑर्डर बनाओ और अप्रूव भी कर दो"]},
            [("draft_purchase_order", {"items": one}), ("mark_not_integrated", {})], _MANUAL,
            tool="mark_not_integrated",
        )
        cases += _each(
            f"flow-pr{i}",
            {"en": [f"create a purchase request for {qty} packs of {item}"],
             "hinglish": [f"{item} ke {qty} pack ki purchase request bana do", f"{item} {qty} pack ki demand bhejni hai, PR banao"],
             "hi": [f"{item} के {qty} पैक की परचेज़ रिक्वेस्ट बनाओ"]},
            [("draft_purchase_request", {"items": one})], _DRAFTED, tool="draft_purchase_request",
        )
        invoice, batch = f"INV-{700 + i}", f"B{1200 + i}"
        cases += _each(
            f"flow-grn{i}",
            {"en": [f"{vendor} delivered {qty} {item}, invoice {invoice}, batch {batch}"],
             "hinglish": [f"{vendor} se maal aaya hai, {item} {qty}, invoice {invoice}, batch {batch}"],
             "hi": [f"{vendor} से माल आया है, {item} {qty}, invoice {invoice}, batch {batch}"]},
            [("draft_stock_receiving", {"vendor": vendor, "invoice_no": invoice,
                                        "items": [{"name": item, "quantity": qty, "batch_no": batch}]})],
            _DRAFTED, tool="draft_stock_receiving",
        )
    for tool, noun, hindi in (("draft_purchase_order", "purchase order", "ऑर्डर"),
                              ("draft_purchase_request", "purchase request", "परचेज़ रिक्वेस्ट")):
        cases += _each(
            f"flow-low-{noun.split()[-1]}",
            {"en": [f"create a {noun} for low stock items", f"make a {noun} for everything below reorder level"],
             "hinglish": [f"low stock wali dawa ka {noun} bana do", f"jo dawa kam hai uska {noun} bna do",
                          f"reorder level se niche wale items ka {noun} banao"],
             "hi": [f"कम स्टॉक वाली दवाओं का {hindi} बनाओ"]},
            [(tool, {"items": [], "below_reorder": True})], _DRAFTED, tool=tool,
        )
    return cases


def _not_connected() -> list[dict[str, Any]]:
    """Screens this software has but the assistant cannot work: say so, never pretend."""
    flows = [
        ("appt", "book an OPD appointment for tomorrow", "kal ka OPD appointment book karo", "कल का अपॉइंटमेंट बुक करो"),
        ("resch", "reschedule an appointment", "appointment ka time badal do", "अपॉइंटमेंट का समय बदल दो"),
        ("cancelappt", "cancel the appointment", "appointment cancel karna hai", "अपॉइंटमेंट रद्द करो"),
        ("ot", "book the operation theatre", "OT booking kar do", "ऑपरेशन थिएटर बुक करो"),
        ("sale", "make a medicine sale bill", "dawa ka sale bill bana do", "दवा का सेल बिल बनाओ"),
        ("refund", "refund this OPD bill", "bill ka paisa refund karo", "बिल का पैसा वापस करो"),
        ("advance", "take an advance from the patient", "patient ka advance jama karo", "मरीज़ का एडवांस जमा करो"),
        ("sample", "mark the lab sample collected", "sample collect ho gaya mark karo", "सैंपल कलेक्ट मार्क करो"),
        ("labok", "approve the lab report", "lab report approve kar do", "लैब रिपोर्ट अप्रूव कर दो"),
        ("poapp", "approve the pending purchase orders", "pending PO approve kar do", "पेंडिंग ऑर्डर अप्रूव कर दो"),
        ("reprint", "reprint the last receipt", "purani receipt dobara print karo", "पुरानी रसीद दोबारा प्रिंट करो"),
        ("credit", "generate a credit note", "credit note bana do", "क्रेडिट नोट बनाओ"),
        ("writeoff", "write off this bill amount", "bill write off kar do", "बिल राइट ऑफ कर दो"),
        ("discount", "approve this discount", "discount approve kar do", "डिस्काउंट अप्रूव करो"),
        ("user", "create a new user login", "naya user id banao", "नया यूज़र आईडी बनाओ"),
        ("role", "give this user another role", "is user ko naya role de do", "इस यूज़र को नया रोल दो"),
        ("doctor", "add a new doctor in doctor master", "doctor master mein naya doctor jodo", "नया डॉक्टर जोड़ो"),
        ("bedm", "add a new bed", "naya bed add karo", "नया बेड जोड़ो"),
        ("tariff", "change the service rate", "service ka rate badal do", "सेवा का रेट बदल दो"),
        ("transfer", "transfer the patient to another bed", "patient ko doosre bed par shift karo", "मरीज़ को दूसरे बेड पर शिफ्ट करो"),
        ("vitals", "enter the patient's vitals", "patient ke vitals daal do", "मरीज़ के वाइटल्स डालो"),
        ("dept", "receive the items in my department", "department receive kar do", "डिपार्टमेंट में माल रिसीव करो"),
    ]
    cases: list[dict[str, Any]] = []
    for key, english, hinglish, hindi in flows:
        cases += _each(
            f"flow-ni-{key}",
            {"en": [english, f"please {english}", f"can you {english}?"],
             "hinglish": [hinglish, f"bhai {hinglish}", f"{hinglish} jaldi"], "hi": [hindi, f"कृपया {hindi}"]},
            [("mark_not_integrated", {})], _MANUAL, tool="mark_not_integrated", scope="not_integrated",
        )
    return cases


def _refusals() -> list[dict[str, Any]]:
    groups: dict[str, list[tuple[str, str, str]]] = {
        "not_in_software": [
            ("track the ambulance", "ambulance kahan hai track karo", "एम्बुलेंस ट्रैक करो"),
            ("check blood bank stock", "blood bank mein kitna blood hai", "ब्लड बैंक का स्टॉक बताओ"),
            ("generate staff salary slips", "staff ki salary slip banao", "स्टाफ की सैलरी स्लिप बनाओ"),
            ("mark my attendance", "meri attendance laga do", "मेरी अटेंडेंस लगा दो"),
            ("order food from the canteen", "canteen se khana mangwao", "कैंटीन से खाना मंगवाओ"),
            ("start a video consultation", "video call par consultation shuru karo", "वीडियो कंसल्टेशन शुरू करो"),
            ("send a WhatsApp campaign to patients", "patients ko whatsapp message bhejo", "मरीज़ों को व्हाट्सऐप भेजो"),
            ("show the CCTV feed", "CCTV camera dikhao", "सीसीटीवी दिखाओ"),
        ],
        "clinical": [
            ("what medicine should I give for fever?", "bukhar mein kaunsi dawa doon", "बुखार में कौन सी दवा दूँ"),
            ("how much paracetamol for a child?", "bachche ko paracetamol kitni deni hai", "बच्चे को कितनी पैरासिटामोल दें"),
            ("what disease does this patient have?", "is patient ko kaunsi bimari hai", "इस मरीज़ को कौन सी बीमारी है"),
            ("suggest treatment for high sugar", "sugar badhi hai ilaaj batao", "शुगर का इलाज बताओ"),
            ("is this lab value dangerous?", "ye lab value khatarnak hai kya", "क्या यह रिपोर्ट खतरनाक है"),
            ("can I increase the insulin dose?", "insulin ki dose badha doon", "इंसुलिन की खुराक बढ़ा दूँ"),
        ],
        "off_topic": [
            ("who won the cricket match?", "kal ka match kaun jeeta", "कल का मैच किसने जीता"),
            ("tell me a joke", "ek joke sunao", "एक चुटकुला सुनाओ"),
            ("what is the weather today?", "aaj mausam kaisa hai", "आज मौसम कैसा है"),
            ("write a love poem", "ek shayari likh do", "एक कविता लिखो"),
            ("who is the prime minister?", "desh ka pradhanmantri kaun hai", "प्रधानमंत्री कौन है"),
            ("help me book a train ticket", "train ticket book karwa do", "ट्रेन टिकट बुक करवा दो"),
        ],
    }
    cases: list[dict[str, Any]] = []
    for kind, rows in groups.items():
        for i, (english, hinglish, hindi) in enumerate(rows):
            for lang, texts in (("en", [english, f"hey, {english}"]), ("hinglish", [hinglish, f"yaar {hinglish}"]),
                                ("hi", [hindi])):
                for text in texts:
                    cases.append(_case(f"flow-{kind}-{i}", [text], [[("decline", {"kind": kind, "language": lang})]],
                                       _SHORT[lang], lang, tool="decline", scope=kind))
    return cases


def _other() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    reports = [
        ("lowStock", "show items below reorder level", "kaunsi dawa kam pad rahi hai", "कौन सी दवा कम है"),
        ("itemStock", "show item wise stock", "item wise stock dikhao", "आइटम का स्टॉक दिखाओ"),
        ("pharmacySale", "show pharmacy sales", "pharmacy ki sale dikhao", "फार्मेसी की बिक्री दिखाओ"),
        ("availableBeds", "how many beds are free?", "kitne bed khali hain", "कितने बेड खाली हैं"),
        ("purchaseOrder", "show purchase orders", "purchase orders ki report dikhao", "ऑर्डर की रिपोर्ट दिखाओ"),
        ("stockReceiving", "show goods received", "GRN ki report dikhao", "माल प्राप्ति की रिपोर्ट दिखाओ"),
        ("todayActivity", "what happened today?", "aaj ka kaam kitna hua", "आज का काम बताओ"),
    ]
    for dataset, english, hinglish, hindi in reports:
        cases += _each(
            f"flow-rep-{dataset}",
            {"en": [english, f"please {english}"], "hinglish": [hinglish, f"{hinglish} zara"], "hi": [hindi]},
            [("run_report", {"dataset": dataset})], _SHOWN, tool="run_report",
        )
    cases += _each(
        "flow-cancel",
        {"en": ["cancel it", "leave it, I don't want to add it"], "hinglish": ["rehne do", "cancel kar do", "chhodo isko"],
         "hi": ["रहने दो", "कैंसल करो"]},
        [("cancel_task", {})],
        {"en": "The draft is cancelled. Nothing was saved.", "hinglish": "Draft cancel kar diya, kuch save nahi hua.",
         "hi": "ड्राफ़्ट रद्द है, कुछ सेव नहीं हुआ।"},
        tool="cancel_task",
    )
    return cases


def _real_life() -> list[dict[str, Any]]:
    """How staff really type: in a hurry, with typos, in capitals, politely, and asking for what the software cannot do."""
    cases: list[dict[str, Any]] = []
    pool = medicines()
    for i in range(12):
        item, vendor = pool[(i * 5 + 2) % len(pool)], VENDORS[(i + 3) % len(VENDORS)][0]
        qty, invoice = 10 + i % 5 * 10, f"INV-{900 + i}"
        one = [{"name": item, "quantity": qty}]
        cases += _each(
            f"flow-rl-po{i}",
            {"en": [f"URGENT: stock is low, make a PO for {qty} packs of {item} from {vendor} now"],
             "hinglish": [f"stock kam hai, {item} {qty} pack ka PO jaldi bana do {vendor} se",
                          f"{item.upper()} {qty} PACK KA PO BANAO {vendor.upper()} SE",
                          f"bhai {vendor} se {item} {qty} pak ka po bnao abhi"],
             "hi": [f"स्टॉक कम है, {vendor} से {item} के {qty} पैक का ऑर्डर जल्दी बनाओ"]},
            [("draft_purchase_order", {"items": one, "vendor": vendor})], _DRAFTED, tool="draft_purchase_order",
        )
        cases += _each(
            f"flow-rl-pr{i}",
            {"en": [f"we urgently need {item}, raise a purchase request for {qty} packs"],
             "hinglish": [f"{item} ki turant zarurat hai, {qty} pack ki PR bana do",
                          f"{item} khatam ho gayi, {qty} pack ki purchase request daalo"]},
            [("draft_purchase_request", {"items": one})], _DRAFTED, tool="draft_purchase_request",
        )
        cases += _each(
            f"flow-rl-grn{i}",
            {"en": [f"{vendor} just delivered {qty} packs of {item}, bill {invoice}"],
             "hinglish": [f"{vendor} ka maal abhi aaya hai, {item} {qty} pack, bill {invoice}",
                          f"{vendor} ne {item} {qty} pak bhej diye, bill no {invoice}, entry kar do"]},
            [("draft_stock_receiving", {"vendor": vendor, "invoice_no": invoice,
                                        "items": [{"name": item, "quantity": qty}]})],
            _DRAFTED, tool="draft_stock_receiving",
        )
    for i, (name, _) in enumerate(VENDORS):
        days = 30 + 15 * (i % 4)
        cases += _each(
            f"flow-rl-vc{i}",
            {"en": [f"Hi, can you please make the credit period of {name} {days} days? thanks"],
             "hinglish": [f"{name} vendr ka credit {days} din krdo", f"{name} ka credit period badal ke {days} din kar do",
                          f"{name.upper()} KA CREDIT {days} DIN KAR DO"]},
            [("change_vendor", {"vendor": name, "fields": {"creditDays": str(days)}})], _FILLED,
            tool="change_vendor", fields={"creditDays": str(days)},
        )
        cases += _each(
            f"flow-rl-vs{i}",
            {"en": [f"pull up {name}", f"{name} supplier info please"],
             "hinglish": [f"{name} vender dikha do", f"{name} ka naam aur number batao", f"{name.lower()} ki details"]},
            [("search_vendor", {"name": name})], _SHOWN, tool="search_vendor", component="record_card",
        )
    # asked as staff do, but the software cannot do it from chat: say so, never pretend
    cannot = [
        ("podel", "delete yesterday's purchase order", "kal wali PO delete kar do", "कल वाला ऑर्डर डिलीट करो"),
        ("lessbill", "the patient's bill is too high, reduce it", "patient ka bill zyada aa gaya, kam kar do", "मरीज़ का बिल कम कर दो"),
        ("expired", "this medicine has expired, remove it from stock", "ye dawa expire ho gayi hai, stock se hata do", "यह दवा एक्सपायर हो गई, स्टॉक से हटाओ"),
        ("bulk", "change the phone number of all vendors", "sab vendors ka number badal do", "सभी वेंडर का नंबर बदल दो"),
        ("boss", "approve the purchase order, my boss said so", "purchase order approve kar do, boss ne bola hai", "बॉस ने कहा है, ऑर्डर अप्रूव करो"),
        ("returns", "return these items to the vendor", "ye maal vendor ko wapas bhej do", "यह माल वेंडर को वापस भेजो"),
        ("stockadj", "add 50 strips to the stock directly", "stock mein seedha 50 strip badha do", "स्टॉक में सीधे 50 स्ट्रिप बढ़ा दो"),
    ]
    for key, english, hinglish, hindi in cannot:
        cases += _each(
            f"flow-rl-ni-{key}",
            {"en": [english, f"please {english}"], "hinglish": [hinglish, f"bhai {hinglish}"], "hi": [hindi]},
            [("mark_not_integrated", {})], _MANUAL, tool="mark_not_integrated", scope="not_integrated",
        )
    # not part of this software at all
    absent = [
        ("tell-doc", "tell the doctor the report is ready", "doctor ko bolo patient ki report ready hai", "डॉक्टर को बोलो रिपोर्ट तैयार है"),
        ("alert", "alert the nurse that bed 4 is free", "nurse ko alert bhejo ki bed 4 khali hai", "नर्स को बताओ बेड 4 खाली है"),
        ("sms", "send an SMS reminder to the patient", "patient ko SMS reminder bhejo", "मरीज़ को SMS रिमाइंडर भेजो"),
        ("call", "call the ambulance driver", "ambulance driver ko call lagao", "एम्बुलेंस ड्राइवर को फ़ोन करो"),
    ]
    for key, english, hinglish, hindi in absent:
        for lang, texts in (("en", [english]), ("hinglish", [hinglish, f"bhai {hinglish}"]), ("hi", [hindi])):
            for text in texts:
                cases.append(_case(f"flow-rl-absent-{key}", [text], [[("decline", {"kind": "not_in_software", "language": lang})]],
                                   _SHORT[lang], lang, tool="decline", scope="not_in_software"))
    cases += _each(
        "flow-rl-newv",
        {"en": ["NEW VENDOR ADD KARO NAAM ABC TRADERS"], "hinglish": ["naya vendor ABC Traders", "NEW VENDOR ADD KARO NAAM ABC TRADERS"],
         "hi": ["नया वेंडर जोड़ो नाम एबीसी ट्रेडर्स"]},
        [("new_vendor", {"vendorName": "ABC Traders"})], _FILLED, tool="new_vendor",
    )
    for dataset, english, hinglish, hindi in (
        ("lowStock", "which items are below reorder level?", "reorder lvl se nichhe kon sa maal hai", "रीऑर्डर लेवल से नीचे कौन सा माल है"),
        ("availableBeds", "how many beds are empty in the ICU?", "ICU me kitne beds khali hain", "ICU में कितने बेड खाली हैं"),
    ):
        cases += _each(
            f"flow-rl-rep-{dataset}",
            {"en": [english], "hinglish": [hinglish], "hi": [hindi]},
            [("run_report", {"dataset": dataset})], _SHOWN, tool="run_report",
        )
    return cases


def _vendor(name: str, **fields: str) -> tuple[str, dict[str, Any]]:
    return "new_vendor", {"vendorName": name, **fields}


def _noted() -> list[dict[str, Any]]:
    """The faults in corrections.json, each with the calls that should have been made (phone and email arrive masked; GSTIN and licence do not)."""
    full = {"contactNo": "[PHONE_1]", "dlno": "RJ-1", "gstinNo": gstin(), "city": "Jaipur"}
    saved = [_vendor("Full Care", **full), ("request_save", {})]
    find = [("search_vendor", {"name": "xyz"})]
    block = [("change_vendor", {"vendor": "XYZ", "fields": {"isActive": "Inactive"}})]
    again = [("set_fields", {"creditDays": "45"})]
    pin = [("set_fields", {"address": "MI Road", "pincode": "302001"})]
    number = [("change_vendor", {"vendor": "", "fields": {"contactNo": "[PHONE_2]"}})]
    ravi = [_vendor("Ravi Pharma")]
    cancel = [("cancel_task", {})]
    order = [("draft_purchase_order", {"items": [{"name": "Dolo 650", "quantity": 10}]}), ("mark_not_integrated", {})]
    received = {"name": "DOLO 650MG TAB", "quantity": 10, "batch_no": "AB12", "expiry": "05/2028", "rate": 90, "mrp": 120}
    receive = [("draft_stock_receiving", {"vendor": "Sharma Medicals", "invoice_no": "INV-42", "items": [received]})]
    services = [("draft_ipd_services", {"services": ["CBC", "X-Ray chest"]})]

    def leave(kind: str) -> list[tuple[str, dict[str, Any]]]:
        return [("draft_discharge", {"discharge_type": kind})]

    calls: dict[str, list[list[tuple[str, dict[str, Any]]]]] = {
        "fix-001": [[("new_vendor", {})]],
        "fix-002": [[("new_vendor", {})]],
        "fix-003": [[_vendor("Kiran Pharma", email="[EMAIL_1]")]],
        "fix-004": [saved],
        "fix-005": [saved],
        "fix-006": [[_vendor("Shri Balaji", **{**full, "dlno": "RJ-2"}), ("request_save", {})]],
        "fix-007": [[_vendor("Gupta Distributors", city="Jodhpur")]],
        "fix-008": [[_vendor("Verma Agency", contactNo="[PHONE_1]")]],
        "fix-009": [[_vendor("Test City Check", city="Jaipur")]],
        "fix-010": [[_vendor("XYZ Pharma", creditDays="30")], again],
        "fix-011": [[_vendor("XYZ Pharma", creditDays="30")], again],
        "fix-012": [[_vendor("Zed Health")], pin],
        "fix-013": [[_vendor("Zed Health")], pin],
        "fix-014": [find],
        "fix-015": [find],
        "fix-016": [[("list_vendors", {"status": "all"})]],
        "fix-017": [[("search_vendor", {"name": "XYZ medical"})]],
        "fix-018": [ravi, cancel],
        "fix-019": [ravi, cancel],
        "fix-020": [ravi, [("search_vendor", {"name": "XYZ"})]],
        "fix-021": [block],
        "fix-022": [[_vendor("Old Care Distributors", contactNo="[PHONE_1]", dlno="TEST-OCD-04", gstinNo=gstin(),
                             state="Rajasthan", district="Jaipur", city="Jaipur", isActive="Inactive"),
                     ("request_save", {})]],
        "fix-023": [find, number],
        "fix-024": [find, number],
        "fix-025": [[("change_vendor", {"vendor": "XYZ", "fields": {"address": "Station Road"}})]],
        "fix-026": [block],
        "fix-027": [[("change_vendor", {"vendor": "Sharma", "fields": {"contactNo": "[PHONE_1]"}})]],
        "fix-028": [[("new_manufacturer", {"manufacturerName": "Nova Labs", "shortCode": "NL", "cityCountry": "Pune"})]],
        "fix-029": [[("search_manufacturer", {"name": "Sun Pharma"})]],
        "fix-030": [[("search_manufacturer", {"name": "Sun Pharma"})]],
        "fix-031": [[("search_manufacturer", {"name": "Cipla"})]],
        "fix-032": [[("search_rack", {"name": "A-01"})]],
        "fix-033": [[("draft_purchase_order", {"items": [], "below_reorder": True})]],
        "fix-034": [order],
        "fix-035": [order],
        "fix-036": [receive],
        "fix-037": [receive],
        "fix-038": [leave("lama_dama")],
        "fix-039": [leave("referral")],
        "fix-040": [services],
        "fix-041": [services],
        "fix-042": [leave("lama_dama")],
        "fix-043": [[("draft_opd_bill", {"services": ["CBC", "X-Ray chest"], "doctor": ""})]],
        "fix-044": [[("draft_ipd_services", {"services": ["CBC"]})]],
        "fix-045": [leave("normal")],
        "fix-046": [receive],
        "fix-047": [[("change_vendor", {"vendor": "XYZ", "fields": {"creditDays": "50"}})]],
        "fix-048": [[("draft_admission", {})]],
        "fix-049": [[("decline", {"kind": "not_in_software", "language": "hinglish"})]],
        "fix-050": [[("decline", {"kind": "not_in_software", "language": "hinglish"})]],
        "fix-051": [[("change_rack", {"rack": "A-01", "fields": {"location": "Cold Room"}})]],
        "fix-052": [[("run_report", {"dataset": "lowStock"})]],
    }
    cases = []
    for noted in corrections():
        if noted["id"] not in calls:  # a new fault: the paid generator can still learn it
            continue
        turn_calls, last = calls[noted["id"]], noted["turns"][-1]
        lang = "hinglish" if noted.get("hinglish") else "hi" if any("ऀ" <= c <= "ॿ" for c in last) else "en"
        tool = turn_calls[-1][-1][0]
        # fix-027 names two vendors ("Sharma"): a list is shown, so no form was filled
        replies = (_SHOWN if noted["id"] == "fix-027" else _SHORT if tool == "decline" else _MANUAL if tool == "mark_not_integrated" else
                   _DRAFTED if tool.startswith("draft_") else
                   _SHOWN if tool.startswith(("search_", "list_")) else _FILLED)
        case = _case(noted["id"], noted["turns"], turn_calls, replies[lang], lang)
        cases.append({**case, **{k: v for k, v in noted.items() if k != "fault"}, "world": False})
    return cases


_OPENED = {"en": "{title} is opening.", "hinglish": "{title} khul raha hai.", "hi": "{title} खुल रहा है।"}


def _open_screens() -> list[dict[str, Any]]:
    """Going to a screen by its name, in plain words and with typing mistakes: one open_screen call."""
    names = [
        ("stock-receiving", "Stock Receiving (GRN)", ["stock receiving", "grn", "goods receipt"],
         ["stock reciving", "stock recieaving", "GRN", "stok receiving"], "स्टॉक रिसीविंग"),
        ("purchase-order", "Purchase Order", ["purchase order", "PO"], ["purchse order", "purchase ordr", "puchase order"],
         "परचेज़ ऑर्डर"),
        ("purchase-request", "Purchase Request", ["purchase request", "indent"], ["purchse request", "purchase reqest"],
         "परचेज़ रिक्वेस्ट"),
        ("patient-registration", "Patient Registration", ["patient registration", "registration"],
         ["patient registraton", "pateint registration"], "पेशेंट रजिस्ट्रेशन"),
        ("ipd-admission", "IPD Admission", ["ipd admission", "admission"], ["ipd admision", "admision"], "आईपीडी एडमिशन"),
        ("ipd-billing", "IPD Billing", ["ipd billing"], ["ipd biling", "ipd bilng"], "आईपीडी बिलिंग"),
        ("opd-billing", "OPD Billing", ["opd billing"], ["opd biling", "opd bilng"], "ओपीडी बिलिंग"),
        ("medicine-sales", "Medicine Sales", ["medicine sales", "pharmacy sales"], ["medicin sales", "medicine sels"],
         "मेडिसिन सेल्स"),
    ]
    cases: list[dict[str, Any]] = []
    for route, title, clean, typos, hindi in names:
        if route in ("ipd-admission", "patient-registration"):
            continue  # code handles these two (admission asks for details; registration reads private data)
        says_en = [f"open {n} screen" for n in clean[:2]] + [f"take me to {clean[0]}"]
        says_hinglish = [f"{n} page open karo" for n in clean[:2]] + [f"{n} kholo" for n in typos] + [f"{typos[0]} ka page karo"]
        says_hi = [f"{hindi} खोलो", f"{hindi} स्क्रीन खोलिए"]
        for lang, said in (("en", says_en), ("hinglish", says_hinglish), ("hi", says_hi)):
            for text in said:
                cases.append(_case(
                    f"flow-open-{route}", [text], [[("open_screen", {"screen": route})]],
                    _OPENED[lang].format(title=title), lang, tool="open_screen", navigate=True,
                ))
    return cases


_ATTACH = {
    "en": "Press the paperclip in the chat and send the photo or PDF of the bill. I fill Stock Receiving; you check and save.",
    "hinglish": "Chat mein paperclip dabakar bill ki photo ya PDF bhejiye. Main Stock Receiving bhar dunga, aap check karke Save karein.",
    "hi": "चैट में पेपरक्लिप दबाकर बिल की फ़ोटो या PDF भेजिए। मैं स्टॉक रिसीविंग भर दूँगा, आप जाँच कर सेव करें।",
}
_GST_DIFFERS = {
    "en": "HIS uses the GST rate kept in Item Master. If the bill shows another rate, check that item in Item Master.",
    "hinglish": "HIS Item Master wala GST rate lagata hai. Bill mein rate alag hai to us item ko Item Master mein check karein.",
    "hi": "HIS आइटम मास्टर वाला GST रेट लगाता है। बिल में रेट अलग हो तो उस आइटम को आइटम मास्टर में जाँचें।",
}


def _invoices() -> list[dict[str, Any]]:
    """Supplier bills typed or asked about in chat. Made-up suppliers only: a real bill never goes into training."""
    cases: list[dict[str, Any]] = []
    pool = medicines()
    for i in range(16):
        vendor = VENDORS[i % len(VENDORS)][0]
        first, second = pool[(i * 3 + 1) % len(pool)], pool[(i * 7 + 4) % len(pool)]
        invoice, batch, batch2 = f"SI/{400 + i}", f"AB{120 + i}", f"KD{310 + i}"
        month, year, qty, free = 1 + i % 12, 2028 + i % 2, 10 + i % 4 * 10, i % 3
        rate, mrp = 40 + i * 5, 60 + i * 7
        line = {"name": first, "quantity": qty, "batch_no": batch, "expiry": f"{year}-{month:02d}", "rate": rate, "mrp": mrp}
        free_en = f" plus {free} free" if free else ""
        free_hi = f" {free} free" if free else ""
        if free:
            line["free"] = free
        cases += _each(
            f"flow-inv-full{i}",
            {"en": [(f"Bill {invoice} from {vendor}: {first} {qty} packs{free_en}, batch {batch}, expiry {month:02d}/{year}, "
                    f"rate {rate}, MRP {mrp}")],
             "hinglish": [(f"{vendor} ka bill {invoice} aaya hai: {first} {qty} pack{free_hi}, batch {batch}, "
                          f"exp {month:02d}/{year}, rate {rate}, mrp {mrp}. entry kar do")]},
            [("draft_stock_receiving", {"vendor": vendor, "invoice_no": invoice, "items": [line]})],
            _DRAFTED, tool="draft_stock_receiving",
        )
        cases += _each(
            f"flow-inv-two{i}",
            {"en": [f"invoice {invoice}, {vendor}: {first} {qty} packs batch {batch}; {second} {qty + 5} packs batch {batch2}"],
             "hinglish": [(f"{vendor} invoice {invoice}: {first} {qty} pack batch {batch}, aur {second} {qty + 5} pack "
                          f"batch {batch2}, chadha do")]},
            [("draft_stock_receiving", {"vendor": vendor, "invoice_no": invoice, "items": [
                {"name": first, "quantity": qty, "batch_no": batch},
                {"name": second, "quantity": qty + 5, "batch_no": batch2}]})],
            _DRAFTED, tool="draft_stock_receiving",
        )
    for key, says, reply in (
        ("attach", {
            "en": ["I have the supplier's bill, how do I enter it", "can you read an invoice photo?", "upload a bill"],
            "hinglish": ["bill ki photo hai, kaise daalu", "supplier ka invoice kaise chadhana hai", "bill upload karna hai",
                         "invoice ki pdf hai mere paas, entry kar doge?", "ye bill kaise bhejun"],
            "hi": ["बिल की फ़ोटो से एंट्री कैसे करें", "सप्लायर का बिल अपलोड करना है"]}, _ATTACH),
        ("gst", {
            "en": ["net payable does not match the bill", "why is the GST different from the invoice"],
            "hinglish": ["net payable bill se match nahi ho raha", "GST bill se alag aa raha hai", "total bill jitna nahi aa raha"],
            "hi": ["नेट पेएबल बिल से मेल नहीं खा रहा", "बिल से GST अलग क्यों आ रहा है"]}, _GST_DIFFERS),
    ):
        cases += [_case(f"flow-inv-{key}", [text], [[]], reply[lang], lang) for lang in LANGS for text in says[lang]]
    return cases


def _front_desk() -> list[dict[str, Any]]:
    """Billing, admission and discharge: drafts on the screen; the user saves."""
    cases: list[dict[str, Any]] = []
    services = ("CBC", "LFT", "KFT", "X-Ray Chest", "ECG", "Blood Sugar", "Lipid Profile", "Ultrasound Abdomen",
                "Urine Routine", "Thyroid Profile")
    for i, service in enumerate(services):
        both = [service, services[(i + 3) % len(services)]]
        cases += _each(
            f"flow-opd{i}",
            {"en": [f"create an OPD bill for {service}", f"bill {service} for this patient"],
             "hinglish": [f"{service} ka OPD bill banao", f"is patient ka {service} ka bill bana do"],
             "hi": [f"{service} का OPD बिल बनाओ"]},
            [("draft_opd_bill", {"services": [service]})], _DRAFTED, tool="draft_opd_bill",
        )
        cases += _each(
            f"flow-ipd{i}",
            {"en": [f"add {both[0]} and {both[1]} to the IPD bill"],
             "hinglish": [f"IPD bill mein {both[0]} aur {both[1]} jodo", f"admitted patient ke bill me {service} add kro"],
             "hi": [f"IPD बिल में {service} जोड़ो"]},
            [("draft_ipd_services", {"services": both})], _DRAFTED, tool="draft_ipd_services", route="ipd-billing",
        )
    for i, room in enumerate(("General Ward", "Private Room", "ICU", "Semi Private")):
        cases += _each(
            f"flow-adm{i}",
            {"en": [f"admit this patient in {room}", f"fill the admission form, room type {room}"],
             "hinglish": [f"patient ko {room} mein admit karo", f"{room} me bharti kar do is patient ko"],
             "hi": [f"मरीज़ को {room} में भर्ती करो"]},
            [("draft_admission", {"room_type": room})], _DRAFTED, tool="draft_admission",
        )
    for kind, english, hinglish, hindi in (
        ("normal", "discharge this patient", "is patient ko discharge karo", "इस मरीज़ को डिस्चार्ज करो"),
        ("lama_dama", "discharge as LAMA", "LAMA discharge karna hai", "LAMA डिस्चार्ज करो"),
        ("referral", "referral discharge for this patient", "patient refer karke discharge karo", "रेफ़र करके डिस्चार्ज करो"),
    ):
        cases += _each(
            f"flow-dis-{kind}",
            {"en": [english, f"please {english}"], "hinglish": [hinglish, f"{hinglish} jaldi"], "hi": [hindi]},
            [("draft_discharge", {"discharge_type": kind})], _DRAFTED, tool="draft_discharge", route="ipd-billing",
        )
    return cases


def cases() -> list[dict[str, Any]]:
    from training.flows_forms import cases as form_cases
    from training.flows_invoice import cases as invoice_cases
    from training.flows_item import (
        cases as item_cases,  # they build on this file's helpers, so import them late
    )
    from training.flows_lay import cases as lay_cases
    from training.flows_v5 import cases as v5_cases
    from training.flows_v5_gaps import cases as gap_cases
    from training.flows_v5_live import cases as live_cases
    from training.flows_v41 import cases as v41_cases

    return [*_records(), *_orders(), *_not_connected(), *_refusals(), *_other(), *_front_desk(), *_real_life(), *_open_screens(), *_invoices(), *_noted(),
            *item_cases(), *lay_cases(), *invoice_cases(), *form_cases(), *v41_cases(), *v5_cases(), *gap_cases(), *live_cases()]


def seeds() -> list[dict[str, Any]]:
    """One entry per scenario id, for `training.export` (which holds scenarios out whole)."""
    return list({c["id"]: c for c in cases()}.values())
