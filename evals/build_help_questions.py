"""Writes evals/help_questions.json: draft support questions and the help page that answers each.

Drafted by the developer from the screens, in English, Hindi and Hinglish. Staff should replace them with the
questions they really ask. Run: uv run python evals/build_help_questions.py
"""

import json
from pathlib import Path

QUESTIONS = {
    "patient_registration": [
        "how do I register a new patient", "naya patient register kaise kare", "नया मरीज़ कैसे रजिस्टर करें",
        "what is UHID and how to avoid a duplicate patient", "purana patient kaise dhundhe", "is middle name required",
        "which name fields are compulsory", "date of birth aur age kaise bhare", "patient ka mobile number kahan likhe",
        "मरीज़ का पता कहाँ भरें", "title select karne se gender kyun badalta hai", "registration save karne se pehle kya check karu",
    ],
    "opd_appointment": [
        "how to book an OPD appointment", "doctor ka appointment kaise lagaye", "अपॉइंटमेंट कैसे बुक करें",
        "slot kaise select kare", "appointment me source type kya hai", "visit type kaise set kare",
        "appointment ka amount kahan dikhta hai", "booking save karne se pehle kya dekhe", "doctor kaise chune appointment me",
        "appointment ki date kaise badle",
    ],
    "opd_billing": [
        "how do I make an OPD bill", "OPD ka bill kaise banaye", "ओपीडी बिल कैसे बनाएं",
        "why do corporate and insurance lock in OPD billing", "line discount kaise calculate hota hai opd bill me",
        "opd billing me service kaise add kare", "bill me co pay aur balance kahan dekhe", "opd bill ke document kahan lagaye",
        "outpatient billing me patient kaise load kare",
    ],
    "ipd_billing": [
        "how does IPD billing work", "IPD ka bill kaise banaye", "भर्ती मरीज़ का बिल कैसे बनाएं",
        "admitted patient ke bill me service kaise jode", "ipd billing me advance kahan dikhta hai",
        "IPD final bill se pehle kya check kare", "ipd bill me discount kaise de",
    ],
    "ipd_admission": [
        "how to admit a patient", "patient ko admit kaise kare", "मरीज़ को भर्ती कैसे करें",
        "admission me bed kaise allot kare", "IPD admission ke liye kya kya chahiye", "admission ke time doctor kahan select kare",
        "ward aur bed category kaise chune admission me",
    ],
    "stock_receiving": [
        "how to enter a GRN", "maal receive kaise kare", "स्टॉक रिसीविंग कैसे करें", "invoice number kahan dale GRN me",
        "batch number kab zaroori hai", "receiving against field kya hai", "GRN post aur save draft me kya fark hai",
        "purana GRN kaise dekhe", "vendor aur receiving store kaise select kare", "expiry date kahan bharni hai stock me",
    ],
    "staff_chat": [
        "how do I start a staff chat", "colleague ko message kaise bheje", "स्टाफ को मैसेज कैसे भेजें",
        "purani conversation kaise dhundhe staff chat me", "search staff and search conversations difference",
    ],
    "vendor_master": [
        "how to add a new vendor", "naya supplier kaise banaye", "नया वेंडर कैसे जोड़ें", "vendor edit kaise kare",
        "vendor name already exists error", "GSTIN galat bata raha hai", "city dropdown khali kyun hai",
        "OTP verify kaise kare vendor ka", "vendor ko band kaise kare", "bahut saare vendor ek saath upload",
    ],
    "manufacturer_master": [
        "how to add a manufacturer", "company master me nayi company kaise jode", "manufacturer ka short code kaise badle",
        "निर्माता कैसे जोड़ें", "manufacturer delete kaise kare", "manufacturer tab kahan hai",
    ],
    "rack_master": [
        "how to add a rack", "naya rack kaise banaye", "नया रैक कैसे जोड़ें", "rack ka location kaise badle",
        "rack code kitne character ka", "rack band kaise kare",
    ],
    "purchase_order": [
        "how to make a purchase order", "PO kaise banaye", "खरीद आदेश कैसे बनाएं", "PO cancel kaise kare",
        "purchase order approve kahan hota hai", "get item by ROL kya hai", "PO by supplier aur PO by item me fark",
        "draft purchase order kahan dikhega", "PO ka status kaise dekhe",
    ],
    "purchase_request": [
        "how to make a purchase request", "purchase request kaise banaye", "purchase request ka status kaise dekhe",
        "purchase request edit kaise kare", "purchase request approve kahan hota hai", "indent kaise bheje",
    ],
    "assistant": [
        "patient list kyon nahi dikh rahi", "lab report assistant se kyun nahi aa rahi", "low stock medicine kaise dekhe",
        "assistant se save kaise hota hai", "kya assistant apne aap save karta hai", "admitted patient report band kyun hai",
        "aaj ki sale assistant se kaise puche", "PO assistant se kaise banwaye", "पेशेंट रिपोर्ट क्यों नहीं दिख रही",
    ],
}

rows = [{"q": q, "source": f"{page}.md"} for page, questions in QUESTIONS.items() for q in questions]
target = Path(__file__).with_name("help_questions.json")
target.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(len(rows), "questions")
