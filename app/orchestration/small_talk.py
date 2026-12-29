"""Replies the code can give without a model: a greeting, and a message that holds several tasks."""

import re

from app.forms.matching import normalise

GREETINGS = frozenset(
    ["hello", "hi", "hii", "hey", "helo", "hello ji", "namaste", "namaskar", "good morning", "good afternoon",
     "good evening", "नमस्ते", "नमस्कार", "हेलो", "हैलो"]
)
GREETING = {
    "en": "Hello! I can help with vendors, purchase, stock, billing, admission and reports. What would you like to do?",
    "hinglish": "Namaste! Main vendor, purchase, stock, billing, admission aur reports mein madad kar sakta hoon. Bataiye, kya karna hai?",
    "hi": "नमस्ते! मैं वेंडर, परचेज़, स्टॉक, बिलिंग, एडमिशन और रिपोर्ट में मदद कर सकता हूँ। बताइए, क्या करना है?",
}

# "phir se" means "again", not "next"
_NEXT = re.compile(r"[\s,.;]+(?:and then|then|aur phir|phir|fir|uske baad|uske bad|फिर|उसके बाद)(?!\s+se\b)[\s,.;]+", re.IGNORECASE)
_ONE_AT_A_TIME = {
    "en": "I do one task per message, so I did the first. Send the next ones one by one: {steps}",
    "hinglish": "Main ek message mein ek hi kaam karta hoon, isliye pehla kiya. Baaki ek ek karke bhejiye: {steps}",
    "hi": "मैं एक संदेश में एक ही काम करता हूँ, इसलिए पहला किया। बाकी एक-एक करके भेजिए: {steps}",
}


_THANKS_WORDS = frozenset(
    "thanks thank you thx ok okay shukriya shukria dhanyavad dhanyawad bahut bohot badiya badhiya accha achha theek thik hai "  # noqa: SIM905
    "great nice good sir ji mam madam sister bhai doctor धन्यवाद शुक्रिया बहुत बढ़िया अच्छा ठीक है जी".split()
)
_THANKS_CORE = frozenset(["thanks", "thank", "thx", "shukriya", "shukria", "dhanyavad", "dhanyawad", "badiya", "badhiya", "धन्यवाद", "शुक्रिया", "बढ़िया"])
THANKS = {
    "en": "You're welcome! Tell me if you need anything else.",
    "hinglish": "Aapka swagat hai! Aur kuch chahiye to bataiye.",
    "hi": "आपका स्वागत है! और कुछ चाहिए तो बताइए।",
}


def is_thanks(message: str) -> bool:
    """True for a message that only says thank you ("thanks, bahut badiya"); one with a task in it is not."""
    words = re.findall(r"[\w\u0900-\u097F]+", message.lower())
    return bool(words) and set(words) <= _THANKS_WORDS and bool(set(words) & _THANKS_CORE)


def is_greeting(message: str) -> bool:
    return normalise(message) in GREETINGS


def first_step(message: str) -> tuple[str, list[str]]:
    """The first task of a message that says "X phir Y phir Z", and the rest. One task stays as it is."""
    parts = [part.strip() for part in _NEXT.split(message) if part.strip()]
    if len(parts) < 2 or any(len(part.split()) < 2 for part in parts):
        return message, []
    return parts[0], parts[1:]


_NEXT_CORE = frozenset("next agla agle agli अगला अगली".split())  # noqa: SIM905
_NEXT_WORDS = _NEXT_CORE | frozenset(
    "haan han ha yes ok okay theek thik hai ab now please plz do to the accha hei he h sir madam ji bhaiya sister suno arre hi hello quick zara jaldi na thanks asap "  # noqa: SIM905
    "kaam kam step task job one wala wali bhi kar karo karoo kro kardo krdo kijiye karein dijiye "
    "हाँ हां ठीक है अब सर मैडम भैया ज़रा जरा सुनिए काम वाला भी कर करो दो कीजिए जल्दी जी प्लीज़ प्लीज".split()
)


def is_next(message: str) -> bool:
    """"haan, ab agla kaam karo": the user wants the next task of the list the last reply gave."""
    words = set(re.findall(r"[\w\u0900-\u097F]+", message.lower()))
    return words <= _NEXT_WORDS and bool(words & _NEXT_CORE)


def later_steps(steps: list[str], language: str) -> str:
    return _ONE_AT_A_TIME[language].format(steps=" | ".join(f'"{step}"' for step in steps))


# "delete the vendor": the reviewed manual says a master record is made Inactive, never deleted.
# "duplicate hata do" is a different question (how to fix a double entry) and is left to the model.
_DELETE = re.compile(
    r"\b(?:delete|remove|hata ?do|hata ?de|hatao|hata|mita ?do|mita ?de)\b|हटा|मिटा|डिलीट", re.IGNORECASE
)
_MASTER = re.compile(r"\b(?:vendor|supplier|manufacturer|rack)\b|वेंडर|सप्लायर|निर्माता|रैक", re.IGNORECASE)
_DUPLICATE = re.compile(r"duplicate|double|do baar|dobara|दो बार", re.IGNORECASE)
_NO_DELETE = {
    "en": "A vendor, manufacturer or rack cannot be deleted in HIS. Open it and set its status to Inactive instead. Tell me which one and I will fill that for you; you press Save.",
    "hinglish": "HIS mein vendor, manufacturer ya rack delete nahi hota; use Inactive kiya jata hai. Bataiye kaun sa, main status Inactive bhar dunga, Save aap dabayenge.",
    "hi": "HIS में वेंडर, मैन्युफैक्चरर या रैक डिलीट नहीं होता; उसे Inactive किया जाता है। बताइए कौन सा, मैं स्टेटस Inactive भर दूँगा, Save आप दबाएँगे।",
}


_MASTER_SCREENS = ("vendor-master", "medical-store-master")


def delete_note(message: str, language: str, route: str = "") -> str:
    """The fixed reply for "delete this vendor/manufacturer/rack", or "" for any other message.
    On a master screen the record is meant even when the sentence only names it ("ORNIDAZOLE ko delete kar do")."""
    on_master_screen = route.split("?")[0] in _MASTER_SCREENS
    if _DELETE.search(message) and (_MASTER.search(message) or on_master_screen) and not _DUPLICATE.search(message):
        return _NO_DELETE[language]
    return ""
