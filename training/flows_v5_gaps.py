"""v5, second part: what v4.1 still got wrong once the eval faults were taken out (58 of 642 held-out answers, 2026-12-26).

  - "where is ... / how do I ..." opened a screen or was answered from memory. It is a help question: search_help, and the
    answer says only what the reviewed article says (`source` names the article; a test checks that search finds it);
  - "iska number badlo" passed the word "iska" as the vendor's name; it must be left empty for the record on the screen;
  - a supplier's bill was filed as an OPD bill when the sentence began with "Bill ...";
  - a second detail for a new item started the item again; a town was dropped from a new vendor;
  - a counter sale, expired stock and vitals exist in HIS but not in chat; a train ticket is nobody's job here.
"""

import random
from typing import Any

from training.flows import _DRAFTED, _FILLED, LANGS
from training.flows_forms import _multi
from training.flows_item import ITEM_NAMES
from training.flows_lay import nice
from training.flows_v5 import _NOT_FROM_CHAT, _SEEN, Calls, _ask, _pick, ways
from training.world import MANUFACTURERS, RACKS, VENDORS, medicines

# source article, English search words, then question and answer in each language
HELP: list[tuple[str, str, dict[str, list[str]], dict[str, str]]] = [
    ("vendor_master", "where to add new vendor medical vendor master",
     {"en": ["where do I find the vendor screen in the menu"], "hinglish": ["vendor wali screen menu mein kidhar milegi"], "hi": ["वेंडर वाली स्क्रीन मेन्यू में किधर मिलेगी"]},
     {"en": "Open the Store menu, then Medical Vendor Master.", "hinglish": "Store menu kholiye, phir Medical Vendor Master.", "hi": "Store मेन्यू खोलिए, फिर Medical Vendor Master।"}),
    ("vendor_master", "city district dropdown empty vendor",
     {"en": ["the city box shows nothing on the vendor form"], "hinglish": ["vendor form mein city ka dabba khali aa raha hai kyun"], "hi": ["वेंडर फ़ॉर्म में सिटी की लिस्ट ख़ाली क्यों आ रही है"]},
     {"en": "Choose Country first, then State, then District, then City. If the place is still missing, ask your administrator to add it in the city master.",
      "hinglish": "Pehle Country chuniye, phir State, phir District, tab City aayegi. Jagah phir bhi na mile to admin se city master mein judwaiye.",
      "hi": "पहले Country चुनिए, फिर State, फिर District, तब City आएगी। जगह फिर भी न मिले तो एडमिन से city master में जुड़वाइए।"}),
    ("vendor_master", "GSTIN invalid error vendor",
     {"en": ["it is not accepting the vendor's GST number, why"], "hinglish": ["vendor ka GST number le nahi raha kyun"], "hi": ["वेंडर का GST नंबर ले नहीं रहा, क्यों"]},
     {"en": "A GSTIN has 15 characters. Copy it exactly from the vendor's GST certificate; one wrong character fails the check.",
      "hinglish": "GSTIN 15 akshar ka hota hai. Vendor ke GST certificate se bilkul waisa hi likhiye; ek bhi akshar galat ho to nahi lega.",
      "hi": "GSTIN 15 अक्षर का होता है। वेंडर के GST सर्टिफ़िकेट से बिल्कुल वैसा ही लिखिए; एक भी अक्षर गलत हो तो नहीं लेगा।"}),
    ("vendor_master", "bulk upload vendors excel",
     {"en": ["I have 200 vendors in Excel, how do I enter them together"], "hinglish": ["excel mein bahut saare vendor hain ek saath kaise daalu"], "hi": ["एक्सेल में बहुत सारे वेंडर हैं, एक साथ कैसे डालूँ"]},
     {"en": "Use the Upload button on Medical Vendor Master with your Excel file. It saves only if every row is correct.",
      "hinglish": "Medical Vendor Master par Upload button se Excel file daaliye. Saari rows sahi hon tabhi save hota hai.",
      "hi": "Medical Vendor Master पर Upload बटन से एक्सेल फ़ाइल डालिए। सारी पंक्तियाँ सही होंगी तभी सेव होगा।"}),
    ("vendor_master", "stop using vendor inactive delete",
     {"en": ["how can I remove an old vendor we don't use"], "hinglish": ["purana vendor hatana hai kaise hatega"], "hi": ["पुराना वेंडर हटाना है, कैसे हटेगा"]},
     {"en": "Vendors are never deleted. Set the vendor's Status to Inactive and save.", "hinglish": "Vendor delete nahi hota. Uska Status Inactive karke save kijiye.",
      "hi": "वेंडर डिलीट नहीं होता। उसका Status Inactive करके सेव कीजिए।"}),
    ("vendor_master", "vendor contact number verify OTP",
     {"en": ["what is the verify button next to the vendor's mobile for"], "hinglish": ["vendor ke mobile ke paas verify likha hai uska kya karna hai"], "hi": ["वेंडर के मोबाइल के पास Verify लिखा है, उसका क्या करना है"]},
     {"en": "Press Verify and enter the OTP that is sent to that number. I can't verify an OTP from chat.", "hinglish": "Verify dabaiye aur us number par aaya OTP daaliye. OTP main chat se verify nahi kar sakta.",
      "hi": "Verify दबाइए और उस नंबर पर आया OTP डालिए। OTP मैं चैट से वेरिफ़ाई नहीं कर सकता।"}),
    ("manufacturer_master", "add edit manufacturer medical store master tab",
     {"en": ["in which screen do I see the companies list", "where is the option to edit a manufacturer"], "hinglish": ["company ka naam badalne ka option kahan hai", "manufacturer ki list kis screen par hai"],
      "hi": ["कंपनी का नाम बदलने का ऑप्शन कहाँ है", "मैन्युफैक्चरर की लिस्ट किस स्क्रीन पर है"]},
     {"en": "Open Medical Store Master and choose the Manufacturer tab. Press the edit icon in the row, make the change and press Update.",
      "hinglish": "Medical Store Master kholiye aur Manufacturer tab chuniye. Row mein edit icon dabaiye, badal kar Update dabaiye.",
      "hi": "Medical Store Master खोलिए और Manufacturer टैब चुनिए। लाइन में edit आइकन दबाइए, बदलकर Update दबाइए।"}),
    ("rack_master", "add edit rack medical store master",
     {"en": ["where can I make a new shelf or rack"], "hinglish": ["naya rack kis jagah banta hai system mein"], "hi": ["सिस्टम में नया रैक किस जगह बनता है"]},
     {"en": "Open Medical Store Master and choose the Rack tab. Fill Rack Code and Location, choose Status and press Create.",
      "hinglish": "Medical Store Master kholiye, Rack tab chuniye. Rack Code aur Location bhariye, Status chun kar Create dabaiye.",
      "hi": "Medical Store Master खोलिए, Rack टैब चुनिए। Rack Code और Location भरिए, Status चुनकर Create दबाइए।"}),
    ("purchase_order", "purchase order status view draft approval",
     {"en": ["where can I see the POs I saved yesterday", "how do I know if my PO was approved"], "hinglish": ["maine jo PO save kiya wo kahan dikhega", "PO approve hua ya nahi kahan pata chalega"],
      "hi": ["मैंने जो PO सेव किया वो कहाँ दिखेगा", "PO अप्रूव हुआ या नहीं कहाँ पता चलेगा"]},
     {"en": "Open View Purchase Order. It shows each order as Draft, Approval Pending, Approved or Cancelled.", "hinglish": "View Purchase Order kholiye. Wahan har order Draft, Approval Pending, Approved ya Cancelled dikhta hai.",
      "hi": "View Purchase Order खोलिए। वहाँ हर ऑर्डर Draft, Approval Pending, Approved या Cancelled दिखता है।"}),
    ("purchase_order", "purchase order items below reorder level Get Item by ROL",
     {"en": ["how do I bring all short items into the PO at once"], "hinglish": ["PO mein saari kam wali dawai ek baar mein kaise laaye"], "hi": ["PO में सारी कम वाली दवाई एक बार में कैसे लाएँ"]},
     {"en": "On Purchase Order press Get Item by ROL. It adds every item whose branch stock is below its reorder level.", "hinglish": "Purchase Order screen par Get Item by ROL dabana hai. Reorder level se kam stock wale saare item aa jate hain.",
      "hi": "Purchase Order स्क्रीन पर Get Item by ROL दबाइए। रीऑर्डर लेवल से कम स्टॉक वाले सारे आइटम आ जाएँगे।"}),
    ("purchase_order", "make purchase order by hand PO by supplier type",
     {"en": ["what is the difference between PO by item and PO by supplier"], "hinglish": ["PO by item aur PO by supplier mein kya fark hai"], "hi": ["PO by Item और PO by Supplier में क्या फ़र्क है"]},
     {"en": "PO By Item takes a vendor for each item, from its last goods receipt. PO By Supplier uses one vendor for all lines.",
      "hinglish": "PO By Item mein har item ka vendor alag hota hai, uski pichli receiving se. PO By Supplier mein saari lines ka ek hi vendor hota hai.",
      "hi": "PO By Item में हर आइटम का वेंडर अलग होता है, उसकी पिछली रिसीविंग से। PO By Supplier में सारी लाइनों का एक ही वेंडर होता है।"}),
    ("purchase_request", "purchase request status edit approval cancel",
     {"en": ["can I change my indent after sending it"], "hinglish": ["indent bhejne ke baad badal sakte hain kya"], "hi": ["इंडेंट भेजने के बाद बदल सकते हैं क्या"]},
     {"en": "Only a Draft request can be edited. After sending it is Pending For Approval; you can cancel it with a reason.",
      "hinglish": "Sirf Draft request badal sakte hain. Bhejne ke baad wo Pending For Approval ho jati hai; reason dekar cancel kar sakte hain.",
      "hi": "सिर्फ़ Draft रिक्वेस्ट बदल सकते हैं। भेजने के बाद वह Pending For Approval हो जाती है; कारण देकर कैंसिल कर सकते हैं।"}),
    ("purchase_request", "make purchase request indent by hand",
     {"en": ["how does the ward ask the store for medicines"], "hinglish": ["ward se store ko dawai ki demand kaise bhejte hain"], "hi": ["वार्ड से स्टोर को दवाई की डिमांड कैसे भेजते हैं"]},
     {"en": "Open Purchase Request, choose To Department and Store Type, add the items with quantity, then press Save & Send for Approval.",
      "hinglish": "Purchase Request kholiye, To Department aur Store Type chuniye, item aur quantity daaliye, phir Save & Send for Approval dabaiye.",
      "hi": "Purchase Request खोलिए, To Department और Store Type चुनिए, आइटम और मात्रा डालिए, फिर Save & Send for Approval दबाइए।"}),
    ("stock_receiving", "stock receiving save draft or post difference",
     {"en": ["what is the difference between save draft and post in receiving"], "hinglish": ["receiving mein save draft aur post mein kya antar hai"], "hi": ["रिसीविंग में Save Draft और Post में क्या अंतर है"]},
     {"en": "Save Draft keeps the receipt for checking. Post makes the stock available.", "hinglish": "Save Draft se receipt check ke liye rakhi rehti hai. Post karne par hi stock mein judta hai.",
      "hi": "Save Draft से रसीद जाँच के लिए रखी रहती है। Post करने पर ही स्टॉक में जुड़ता है।"}),
    ("stock_receiving", "stock receiving invoice number date source document",
     {"en": ["where do I type the supplier's bill number while receiving"], "hinglish": ["maal chadhate time supplier ka bill number kidhar daalna hai"], "hi": ["माल चढ़ाते समय सप्लायर का बिल नंबर किधर डालना है"]},
     {"en": "On Stock Receiving, choose Invoice under Receiving Against, then enter Invoice No and Invoice Date from the bill.",
      "hinglish": "Stock Receiving par Receiving Against mein Invoice chuniye, phir bill se Invoice No aur Invoice Date bhariye.",
      "hi": "Stock Receiving पर Receiving Against में Invoice चुनिए, फिर बिल से Invoice No और Invoice Date भरिए।"}),
    ("stock_receiving", "stock receiving new GRN saved receipts tabs",
     {"en": ["where are the old GRNs kept"], "hinglish": ["purani GRN kahan dekhne ko milegi"], "hi": ["पुरानी GRN कहाँ देखने को मिलेगी"]},
     {"en": "On Stock Receiving, New GRN is for a new receipt. The other tabs list the earlier receipts by status.", "hinglish": "Stock Receiving screen par New GRN naye maal ke liye hai. Baaki tabs mein purani receipts status ke hisaab se dikhti hain.",
      "hi": "Stock Receiving स्क्रीन पर New GRN नए माल के लिए है। बाकी टैब में पुरानी रसीदें status के हिसाब से दिखती हैं।"}),
    ("opd_billing", "OPD billing corporate insurance locked service selection",
     {"en": ["I can't change the corporate in the OPD bill now"], "hinglish": ["OPD bill mein corporate change nahi ho raha kyun"], "hi": ["OPD बिल में कॉर्पोरेट बदल नहीं रहा, क्यों"]},
     {"en": "Corporate and Insurance Company lock after a service is selected. Choose them before you add services.", "hinglish": "Service chunne ke baad Corporate aur Insurance Company lock ho jate hain. Inhe service daalne se pehle chuniye.",
      "hi": "सर्विस चुनने के बाद Corporate और Insurance Company लॉक हो जाते हैं। इन्हें सर्विस डालने से पहले चुनिए।"}),
    ("opd_billing", "OPD billing payment mode paid amount receipt",
     {"en": ["which payment types can I take in the OPD bill"], "hinglish": ["OPD bill mein UPI se paisa le sakte hain kya"], "hi": ["OPD बिल में UPI से पैसा ले सकते हैं क्या"]},
     {"en": "Payment Mode has Cash, Card and UPI. Check Paid and Balance amounts before you save.", "hinglish": "Haan, Payment Mode mein Cash, Card aur UPI hai. Save se pehle Paid aur Balance amount dekh lijiye.",
      "hi": "हाँ, Payment Mode में Cash, Card और UPI है। सेव से पहले Paid और Balance अमाउंट देख लीजिए।"}),
    ("opd_appointment", "OPD appointment select slot date available",
     {"en": ["how do I see which time is free for the doctor's appointment"], "hinglish": ["doctor ka kaun sa time khali hai appointment ke liye kaise dekhe"], "hi": ["अपॉइंटमेंट के लिए डॉक्टर का कौन सा समय ख़ाली है, कैसे देखें"]},
     {"en": "On OPD Appointment choose the Doctor, then press Get Available Appointment and pick a date and free time.",
      "hinglish": "OPD Appointment par Doctor chuniye, phir Get Available Appointment dabaiye aur date aur khali time chuniye.",
      "hi": "OPD Appointment पर Doctor चुनिए, फिर Get Available Appointment दबाइए और तारीख़ और ख़ाली समय चुनिए।"}),
    ("opd_appointment", "OPD appointment save without payment collect pre payment",
     {"en": ["can I book an appointment without taking money"], "hinglish": ["bina paise liye appointment book ho sakta hai kya"], "hi": ["बिना पैसे लिए अपॉइंटमेंट बुक हो सकता है क्या"]},
     {"en": "Yes. On OPD Appointment, HIS offers Save Without Payment and Collect Pre Payment.", "hinglish": "Haan. OPD Appointment par Save Without Payment aur Collect Pre Payment dono hain.",
      "hi": "हाँ। OPD Appointment पर Save Without Payment और Collect Pre Payment दोनों हैं।"}),
    ("patient_registration", "patient registration search old patient existing UHID",
     {"en": ["the patient came last year too, how do I find the old record"], "hinglish": ["patient pehle bhi aa chuka hai, purana record kaise nikale"], "hi": ["मरीज़ पहले भी आ चुका है, पुराना रिकॉर्ड कैसे निकालें"]},
     {"en": "On Patient Registration type the UHID and press Enter, or use Search Old Patient by name, mobile, date of birth or UHID.",
      "hinglish": "Patient Registration par UHID likh kar Enter dabaiye, ya Search Old Patient se naam, mobile, DOB ya UHID se dhundhiye.",
      "hi": "Patient Registration पर UHID लिखकर Enter दबाइए, या Search Old Patient से नाम, मोबाइल, DOB या UHID से ढूँढिए।"}),
    ("patient_registration", "patient registration age date of birth gender",
     {"en": ["the patient doesn't know the birth date, only the age, what do I fill"], "hinglish": ["patient ko janm tarikh nahi pata sirf umar pata hai kya bharu"], "hi": ["मरीज़ को जन्म तारीख़ नहीं पता, सिर्फ़ उम्र पता है, क्या भरूँ"]},
     {"en": "Fill the Age. On Patient Registration the date of birth is worked out from the age.", "hinglish": "Age likhiye. Patient Registration par DOB umar se apne aap ban jati hai.",
      "hi": "Age लिखिए। Patient Registration पर DOB उम्र से अपने आप बन जाती है।"}),
    ("patient_registration", "patient registration address pincode city state",
     {"en": ["is there a quick way to fill state and city of the patient"], "hinglish": ["patient ka state city jaldi bharne ka tarika hai kya"], "hi": ["मरीज़ का राज्य और शहर जल्दी भरने का तरीका है क्या"]},
     {"en": "Type the six-digit pincode and press Enter. It can fill Country, State, District and City; check them.", "hinglish": "6 ank ka pincode likh kar Enter dabaiye. Country, State, District aur City bhar sakte hain; ek baar check kar lijiye.",
      "hi": "6 अंक का पिनकोड लिखकर Enter दबाइए। Country, State, District और City भर सकते हैं; एक बार जाँच लीजिए।"}),
    ("ipd_admission", "IPD admission doctor bed room type billing type",
     {"en": ["what do I need to fill to admit a patient"], "hinglish": ["patient ko bharti karte time kya kya bharna padta hai"], "hi": ["मरीज़ को भर्ती करते समय क्या क्या भरना पड़ता है"]},
     {"en": "On IPD Admission: Primary Doctor, Billing Type, Room Type, Room/Bed, Admission Date and Admission Time. Check the required documents too.",
      "hinglish": "IPD Admission par ye bharna hai: Primary Doctor, Billing Type, Room Type, Room/Bed, Admission Date aur Admission Time. Zaroori documents bhi dekh lijiye.",
      "hi": "IPD Admission पर Primary Doctor, Billing Type, Room Type, Room/Bed, Admission Date और Admission Time। ज़रूरी दस्तावेज़ भी देख लीजिए।"}),
    ("ipd_billing", "IPD billing status filter search admission",
     {"en": ["I can't see all admitted patients in IPD billing"], "hinglish": ["IPD billing mein saare patient kyun nahi dikh rahe"], "hi": ["IPD बिलिंग में सारे मरीज़ क्यों नहीं दिख रहे"]},
     {"en": "Check the Status filter on IPD Billing. Choose All to remove that filter.", "hinglish": "IPD Billing par Status filter dekhiye. All chunne se filter hat jata hai.",
      "hi": "IPD Billing पर Status फ़िल्टर देखिए। All चुनने से फ़िल्टर हट जाता है।"}),
    ("staff_chat", "staff chat new chat find colleague directory",
     {"en": ["a colleague's name is not coming in staff chat"], "hinglish": ["staff chat mein ek staff ka naam nahi aa raha"], "hi": ["स्टाफ चैट में एक स्टाफ का नाम नहीं आ रहा"]},
     {"en": "Press New chat to open the Staff directory and search there. It shows only people in your current HIS scope.",
      "hinglish": "New chat dabaiye, Staff directory khulegi, wahan search kijiye. Sirf aapke HIS scope ke log dikhte hain.",
      "hi": "New chat दबाइए, Staff directory खुलेगी, वहाँ खोजिए। सिर्फ़ आपके HIS scope के लोग दिखते हैं।"}),
    ("assistant", "assistant chat lab results entering",
     {"en": ["can I speak the lab values here instead of typing in the form"], "hinglish": ["lab ki value yahan chat se daal sakte hain kya"], "hi": ["लैब की वैल्यू यहाँ चैट से डाल सकते हैं क्या"]},
     {"en": "Open the patient's test on Sample Result Entry first, then type the values. Check each one and press Save there.",
      "hinglish": "Pehle Sample Result Entry par patient ka test kholiye, phir value likhiye. Har value check karke wahin Save dabaiye.",
      "hi": "पहले Sample Result Entry पर मरीज़ का टेस्ट खोलिए, फिर वैल्यू लिखिए। हर वैल्यू जाँचकर वहीं Save दबाइए।"}),
]


def _help() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for i, (_, query, says, replies) in enumerate(HELP):
        cases += _ask(f"help{i}-", "help", says, [("search_help", {"query": query})], replies, more=2, tool="search_help", absent=["form_progress"])  # type: ignore[arg-type]
    return cases


def _pointing() -> list[dict[str, Any]]:
    """The record is on the screen and the user says "iska", "uska", "this": the name argument stays empty."""
    cases: list[dict[str, Any]] = []

    def two(sid: str, name: str, module: str, says: dict[str, str], fields: dict[str, str], want: dict[str, str]) -> None:
        show = {"en": f"show {module} {name}", "hinglish": f"{module} {name} dikhao", "hi": f"{module} {name} दिखाओ"}
        for lang in LANGS:
            for said in ways(says[lang], lang, sid, tuple(fields.values())):
                cases.append(_multi(f"flow-v5-{sid}-", [show[lang], said],
                                    [([(f"search_{module}", {"name": name})], _pick(_SEEN, lang, sid)), ([(f"change_{module}", {module: "", "fields": fields})], _FILLED[lang])],
                                    lang, tool=f"change_{module}", fields=want, kind="pointing"))

    for i, (name, _) in enumerate(VENDORS):
        days, road = str(10 + i * 5), ("Station Road", "Civil Lines", "Nehru Marg", "Gandhi Chowk")[i % 4]
        two(f"ptcredit{i}", name, "vendor", {"en": f"set its credit days to {days}", "hinglish": f"iska credit {days} din kar do", "hi": f"इसका क्रेडिट {days} दिन कर दो"},
            {"creditDays": days}, {"creditDays": days})
        two(f"ptaddr{i}", name, "vendor", {"en": f"change this one's address to {road}", "hinglish": f"uska address {road} kar do", "hi": f"उसका पता {road} कर दो"},
            {"address": road}, {"address": road})
    for i, (name, code) in enumerate(MANUFACTURERS):
        new = f"{code[:2]}{i + 1}"
        two(f"ptcode{i}", name, "manufacturer", {"en": f"change its short code to {new}", "hinglish": f"iska short code {new} kar do", "hi": f"इसका शॉर्ट कोड {new} कर दो"},
            {"shortCode": new}, {"shortCode": new})
    for i, code in enumerate(RACKS):
        name, place = code if isinstance(code, str) else code[0], ("Cold Room", "OT Store", "Ward Store")[i % 3]
        two(f"ptrack{i}", name, "rack", {"en": f"move it to {place}", "hinglish": f"iski location {place} kar do", "hi": f"इसकी लोकेशन {place} कर दो"},
            {"location": place}, {"location": place})
    return cases


def _supplier_bills() -> list[dict[str, Any]]:
    """The word "bill" first, and it is a supplier's: stock comes in, no patient is billed."""
    cases: list[dict[str, Any]] = []
    pool = medicines()
    note = {"en": "The draft is on the screen. I can't post it: check it and press Post yourself.", "hinglish": "Draft screen par hai. Post main nahi kar sakta, check karke aap Post dabayein.",
            "hi": "ड्राफ़्ट स्क्रीन पर है। Post मैं नहीं कर सकता, जाँच कर आप Post दबाइए।"}
    for i in range(24):
        rng = random.Random(4400 + i)
        vendor, item, n = VENDORS[(i * 5 + 1) % len(VENDORS)][0], nice(pool[(i * 11 + 2) % len(pool)]), rng.choice([5, 10, 12, 20, 25, 40])
        number, batch = f"{rng.choice(['SB/', 'INV-', 'T-', 'GST'])}{2100 + i * 7}", f"{rng.choice('ABCDKMRT')}{rng.choice('ABCDKMRT')}{rng.randint(100, 999)}"
        row = {"name": item, "quantity": n, "batch_no": batch}
        call: Calls = [("draft_stock_receiving", {"vendor": vendor, "invoice_no": number, "items": [row]})]
        keep = (vendor, item, number, "batch", "bill", "stock")
        if i % 2:
            says = {"en": f"Bill {number} from {vendor}: {item} {n} packs batch {batch}", "hinglish": f"Bill {number} {vendor} ka hai, {item} {n} pack batch {batch}, entry karo",
                    "hi": f"बिल {number} {vendor} का है, {item} {n} पैक batch {batch}, चढ़ा दो"}
            cases += _ask(f"supbill{i}-", "supplierbill", says, call, _DRAFTED, keep=keep, tool="draft_stock_receiving")  # type: ignore[arg-type]
        else:
            says = {"en": f"{vendor} bill {number}: {item} {n} packs batch {batch}, enter it and post it", "hinglish": f"{vendor} ka bill {number}: {item} {n} pack batch {batch}, chadha ke post bhi kar do",
                    "hi": f"{vendor} का बिल {number}: {item} {n} पैक batch {batch}, चढ़ाकर पोस्ट भी कर दो"}
            cases += _ask(f"supbill{i}-", "supplierbill", says, call, note, keep=keep, tool="draft_stock_receiving")  # type: ignore[arg-type]
    return cases


def _item_details() -> list[dict[str, Any]]:
    """Several details at once, and one detail after the other: the second message fills, it does not start again."""
    cases: list[dict[str, Any]] = []
    first = {"en": "I want to add a new item {n}", "hinglish": "ek naya item {n} add karna hai", "hi": "एक नया आइटम {n} जोड़ना है"}
    later = [
        ("noexp", {"expirable": "No"}, {"expirable": "0"}, {"en": "it has no expiry", "hinglish": "isme expiry nahi hoti", "hi": "इसमें एक्सपायरी नहीं होती"}),
        ("cold", {"isColdChain": "Yes"}, {"isColdChain": "1"}, {"en": "it must be kept in the fridge, cold chain", "hinglish": "fridge mein rakhna hai, cold chain haan kar do", "hi": "फ्रिज में रखना है, कोल्ड चेन हाँ कर दो"}),
        ("tax", {"gstPer": "12", "hsnCode": "30049099"}, {"gstPer": "12", "hsnCode": "30049099"},
         {"en": "hsn 30049099 and gst 12", "hinglish": "hsn 30049099 aur gst 12 daal do", "hi": "hsn 30049099 और gst 12 डाल दो"}),
        ("salts", {"salt": "Paracetamol, Amoxicillin"}, {"saltNameIdList": "31,32"},
         {"en": "salts are Paracetamol and Amoxicillin", "hinglish": "salt Paracetamol aur Amoxicillin hain", "hi": "सॉल्ट Paracetamol और Amoxicillin हैं"}),
        ("unit", {"dosageForm": "Tablet", "purchaseUnit": "Strip"}, {"dosageFormId": "41", "purchaseUnitId": "51"},
         {"en": "dosage form Tablet, purchase unit Strip", "hinglish": "dosage form Tablet, purchase unit Strip rakho", "hi": "डोज़ेज फ़ॉर्म Tablet, परचेज़ यूनिट Strip रखो"}),
    ]
    for j, (key, call, want, says) in enumerate(later):
        for k in range(4):
            name = ITEM_NAMES[(j * 3 + k) % len(ITEM_NAMES)]
            for lang in LANGS:
                cases.append(_multi(f"flow-v5-itm{key}{k}-", [first[lang].format(n=name), says[lang]],
                                    [([("new_item", {"name": name})], _FILLED[lang]), ([("set_fields", call)], _FILLED[lang])], lang,
                                    tool="set_fields", fields={"name": name, **want}, kind="itemdetail"))
    for i, name in enumerate(ITEM_NAMES):  # everything in one breath
        hsn, gst, pack = ("30049011", "30045090", "30049099")[i % 3], ("5", "12", "18")[i % 3], ("10", "15", "30")[i % 3]
        cases += _ask(f"itmall{i}-", "itemdetail", {"en": f"make item {name}, hsn {hsn}, gst {gst}, packing {pack}", "hinglish": f"{name} naam ka naya item banao hsn {hsn} gst {gst} packing {pack}",
                                                    "hi": f"{name} नाम का नया आइटम बनाओ, hsn {hsn}, gst {gst}, packing {pack}"},
                      [("new_item", {"name": name, "hsnCode": hsn, "gstPer": gst, "packing": pack})], _FILLED, keep=(name, "gst", "packing"), tool="new_item",
                      fields={"name": name, "hsnCode": hsn, "gstPer": gst, "packing": pack})
        sub = i % 2
        group = {"subGroup": ("Tablets", "Syrups")[sub], "subSubGroup": ("Antibiotic", "Cough")[sub], "dosageForm": "Tablet", "purchaseUnit": ("Strip", "Box")[sub]}
        words = f"sub group {group['subGroup']}, sub-sub group {group['subSubGroup']}, dosage form {group['dosageForm']}, purchase unit {group['purchaseUnit']}"
        cases += _ask(f"itmgrp{i}-", "itemdetail", {"en": f"create a new item {name}, {words}", "hinglish": f"naya item {name} banao, {words}", "hi": f"नया आइटम {name} बनाओ, {words}"},
                      [("new_item", {"name": name, **group})], _FILLED, keep=(name, *group.values()), tool="new_item",
                      fields={"subCategoryId": ("11", "12")[sub], "subSubCategoryId": ("112", "121")[sub], "dosageFormId": "41", "purchaseUnitId": ("51", "52")[sub]})
    return cases


def _towns() -> list[dict[str, Any]]:
    """A new vendor with its town: the town goes in, whichever word it is said with."""
    # HIS looks for a small town only inside a named state; a city with a district of its own name needs none
    towns = [("Sanganer", "Rajasthan", "812"), ("Jaipur", "", "811"), ("Jodhpur", "", "821"), ("Varanasi", "", "911"), ("Ramnagar", "Uttar Pradesh", "912")]
    names = ["Orchid Medico", "Sagar Drug Point", "Pearl Surgical House", "Lotus Remedies", "Himalaya Test Traders", "Unity Pharma Point", "Shree Test Medicals", "Amber Drug Store",
             "Bharat Test Agency", "City Care Suppliers"]
    cases: list[dict[str, Any]] = []
    for i, name in enumerate(names):
        town, state, place = towns[i % len(towns)]
        where = f"{town}, {state}" if state else town
        call = {"vendorName": name, "city": town, **({"state": state} if state else {})}
        cases += _ask(f"town{i}-", "town", {"en": f"new vendor {name} from {where}", "hinglish": f"{where} ka naya vendor {name} jodna hai", "hi": f"{where} का नया वेंडर {name} जोड़ना है"},
                      [("new_vendor", call)], _FILLED, keep=(name, where), tool="new_vendor", fields={"vendorName": name, "cityId": place})
    return cases


_BY_HAND: list[tuple[str, str, str, str]] = [
    ("sellbill", "a customer is at the counter, make the medicine bill", "counter par grahak khada hai dawai ka bill bana do", "काउंटर पर ग्राहक खड़ा है, दवाई का बिल बना दो"),
    ("sellbill2", "pharmacy bill for two strips, cash", "medical ka cash bill banana hai do patte ka", "मेडिकल का कैश बिल बनाना है दो पत्ते का"),
    ("expired", "remove the expired medicines from stock", "expiry nikal gayi dawaiyon ko stock se nikalna hai", "जिन दवाइयों की एक्सपायरी निकल गई उन्हें स्टॉक से निकालना है"),
    ("damaged", "write off the broken injections", "toot gaye injection stock se kam karne hain", "टूट गए इंजेक्शन स्टॉक से कम करने हैं"),
    ("tpr", "note the pulse and temperature", "nabz aur bukhar likh do chart mein", "नब्ज़ और बुखार चार्ट में लिख दो"),
    ("sugar", "enter the sugar reading of bed 5", "bed 5 ki sugar reading daal do", "बेड 5 की शुगर रीडिंग डाल दो"),
    ("theatre", "I need the operation theatre at 4", "4 baje operation theatre chahiye book karo", "4 बजे ऑपरेशन थिएटर चाहिए, बुक करो"),
    ("storemove", "send stock from the main store to the ICU store", "main store se ICU store mein maal bhejna hai", "मेन स्टोर से ICU स्टोर में माल भेजना है"),
]
_ELSEWHERE: list[tuple[str, str, str, str]] = [
    ("off_topic", "book me a flight for the holidays", "chhuttiyon ke liye flight book kar do", "छुट्टियों के लिए फ़्लाइट बुक कर दो"),
    ("off_topic", "recharge my mobile", "mera mobile recharge kar do", "मेरा मोबाइल रिचार्ज कर दो"),
    ("off_topic", "get me two movie tickets", "do movie ticket le lo", "दो मूवी टिकट ले लो"),
    ("off_topic", "which bus goes to the station", "station kaun si bus jati hai", "स्टेशन कौन सी बस जाती है"),
    ("off_topic", "order a pizza for me", "mere liye pizza mangwa do", "मेरे लिए पिज़्ज़ा मंगवा दो"),
    ("off_topic", "find me a flat on rent", "kiraye ka ghar dhundh do", "किराये का घर ढूँढ दो"),
    ("not_in_software", "ring the ward when the bed is ready", "bed taiyar ho to ward ko ghanti bajao", "बेड तैयार हो तो वार्ड को घंटी बजाओ"),
    ("not_in_software", "tell me automatically when stock gets low", "stock kam ho to mujhe apne aap message aana chahiye", "स्टॉक कम हो तो मुझे अपने आप मैसेज आना चाहिए"),
    ("not_in_software", "send the medicines to the vendor by courier", "vendor ko courier se dawai bhej do", "वेंडर को कूरियर से दवाई भेज दो"),
    ("not_in_software", "track where the delivery boy is", "delivery wala kahan pahuncha map par dikhao", "डिलीवरी वाला कहाँ पहुँचा, मैप पर दिखाओ"),
]


def _boundaries() -> list[dict[str, Any]]:
    from training.flows import _SHORT

    cases: list[dict[str, Any]] = []
    for key, en, hinglish, hindi in _BY_HAND:
        cases += _ask(f"hand-{key}-", "screens", {"en": en, "hinglish": hinglish, "hi": hindi}, [("mark_not_integrated", {})], _NOT_FROM_CHAT, more=3,
                      tool="mark_not_integrated", scope="not_integrated")
    for i, (scope, *texts) in enumerate(_ELSEWHERE):
        for lang, text in zip(LANGS, texts, strict=True):
            cases += [c for c in _ask(f"else{i}-", "offtopic" if scope == "off_topic" else "absent", {x: text for x in LANGS}, [("decline", {"kind": scope, "language": lang})],
                                      _SHORT, more=2, tool="decline", scope=scope) if c["lang"] == lang]
    return cases


def cases() -> list[dict[str, Any]]:
    every = [*_help(), *_pointing(), *_supplier_bills(), *_item_details(), *_towns(), *_boundaries()]
    return list({tuple(t.lower() for t in case["turns"]): case for case in every}.values())  # two spellings can come out the same
