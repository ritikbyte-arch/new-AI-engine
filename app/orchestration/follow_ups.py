"""Related questions under an answer, by topic. Written here, not by a model: they cost no tokens and can only
offer what the assistant really does. Each one is sent as typed when the user taps it, so none carries a made-up
name, and each is shown only with the right it needs."""

import re

from app.agents.context import Turn

# topic -> (right needed, question)
TOPICS: dict[str, list[tuple[str, str]]] = {
    "vendor": [
        ("vendor.read", "Vendor list dikhao"),
        ("vendor.read", "Active vendors kitne hain?"),
        ("vendor.read", "Inactive vendors dikhao"),
        ("vendor.create", "Naya vendor add karo"),
        ("vendor.update", "Vendor edit kaise karte hain?"),
        ("vendor.update", "Vendor band kaise karte hain?"),
        ("vendor.create", "Vendor ka GSTIN invalid kyun bata raha hai?"),
        ("purchaseOrder.read", "Is mahine vendor wise purchase orders"),
        ("stockReceiving.read", "Is mahine vendor wise GRN amount"),
        ("vendor.read", "Vendor Master kholo"),
    ],
    "manufacturer": [
        ("manufacturer.read", "Manufacturer list dikhao"),
        ("manufacturer.read", "Active manufacturers kitne hain?"),
        ("manufacturer.read", "Inactive manufacturers dikhao"),
        ("manufacturer.create", "Naya manufacturer add karo"),
        ("manufacturer.update", "Manufacturer edit kaise karte hain?"),
        ("storeItem.read", "Manufacturer wise items kitne hain?"),
        ("manufacturer.read", "Manufacturer Master kholo"),
    ],
    "rack": [
        ("rack.read", "Rack list dikhao"),
        ("rack.read", "Active racks kitne hain?"),
        ("rack.create", "Naya rack add karo"),
        ("rack.update", "Rack edit kaise karte hain?"),
        ("storeItem.read", "Rack wise items kitne hain?"),
        ("rack.read", "Rack Master kholo"),
    ],
    "purchaseOrder": [
        ("purchaseOrder.read", "Is mahine ke purchase orders"),
        ("purchaseOrder.read", "Is mahine status wise purchase orders"),
        ("purchaseOrder.read", "Is mahine vendor wise purchase orders"),
        ("purchaseOrder.create", "Low stock ka PO banao"),
        ("purchaseOrder.create", "Purchase order kaise banate hain?"),
        ("purchaseOrder.read", "Purchase order approve aur cancel kaise hota hai?"),
        ("lowStock.read", "Low stock items dikhao"),
    ],
    "purchaseRequest": [
        ("purchaseRequest.read", "Is mahine ke purchase requests"),
        ("purchaseRequest.read", "Is mahine status wise purchase requests"),
        ("purchaseRequest.create", "Low stock ki purchase request banao"),
        ("purchaseRequest.create", "Purchase request kaise banate hain?"),
        ("purchaseRequest.read", "Purchase request approve aur cancel kaise hota hai?"),
    ],
    "stockReceiving": [
        ("stockReceiving.read", "Is mahine ke GRN"),
        ("stockReceiving.read", "Is mahine vendor wise GRN amount"),
        ("stockReceiving.read", "Is mahine store wise GRN"),
        ("stockReceiving.create", "Chat se stock receive kaise karte hain?"),
        ("purchaseOrder.read", "Is mahine ke purchase orders"),
    ],
    "stock": [
        ("lowStock.read", "Low stock items dikhao"),
        ("storeItem.read", "Group wise items kitne hain?"),
        ("storeItem.read", "Manufacturer wise items kitne hain?"),
        ("storeItem.read", "Rack wise items kitne hain?"),
        ("itemStock.read", "Department wise stock dikhao"),
        ("purchaseOrder.create", "Low stock ka PO banao"),
        ("purchaseRequest.create", "Low stock ki purchase request banao"),
    ],
    "sales": [
        ("pharmacySale.read", "Aaj ki pharmacy sale"),
        ("pharmacySale.read", "Is mahine ki pharmacy sale"),
        ("pharmacySale.read", "Is mahine store wise sale"),
        ("pharmacySale.read", "Is mahine date wise sale"),
        ("todayActivity.read", "Aaj ka collection dikhao"),
    ],
    "opd": [
        ("opdPatient.read", "Aaj ke OPD patients dikhao"),
        ("opdPatient.read", "Is mahine doctor wise OPD patients"),
        ("patientRegistration.create", "Patient registration kaise karte hain?"),
        ("opdBilling.create", "Chat se OPD bill kaise banate hain?"),
        ("opdBilling.create", "OPD appointment kaise book karte hain?"),
        ("todayActivity.read", "Aaj ka collection dikhao"),
    ],
    "ipd": [
        ("admittedPatient.read", "Admitted patients dikhao"),
        ("admittedPatient.read", "Doctor wise admitted patients"),
        ("availableBeds.read", "Khali bed kitne hain?"),
        ("availableBeds.read", "Ward wise khali bed dikhao"),
        ("ipdBill.read", "Admitted patients ke IPD bills dikhao"),
        ("ipdAdmission.create", "Chat se IPD admission kaise karte hain?"),
        ("ipdBilling.create", "IPD bill mein service chat se kaise add karte hain?"),
        ("ipdDischarge.fill", "Chat se discharge kaise karte hain?"),
    ],
    "lab": [
        ("labTest.read", "Aaj ke lab tests dikhao"),
        ("labTest.read", "Is mahine stage wise lab tests"),
        ("labTest.read", "Is mahine test wise lab tests"),
        ("labResult.create", "Lab result chat se kaise bharte hain?"),
        ("radiologyReport.create", "Radiology report chat se kaise likhte hain?"),
    ],
}

_DATASETS = {
    "storeItem": "stock", "itemStock": "stock", "lowStock": "stock", "pharmacySale": "sales",
    "purchaseOrder": "purchaseOrder", "purchaseRequest": "purchaseRequest", "stockReceiving": "stockReceiving",
    "opdPatient": "opd", "todayActivity": "opd", "labTest": "lab", "ipdBill": "ipd",
    "admittedPatient": "ipd", "availableBeds": "ipd",
}
_TOOLS = {
    "draft_purchase_order": "purchaseOrder", "draft_purchase_request": "purchaseRequest",
    "draft_stock_receiving": "stockReceiving", "draft_opd_bill": "opd", "draft_ipd_services": "ipd",
    "draft_admission": "ipd", "draft_discharge": "ipd",
}
# first match wins, so the narrower words come first
_WORDS = [
    ("vendor", r"vendors?|supplier|dealer"),
    ("manufacturer", r"manufacturers?"),
    ("rack", r"racks?"),
    ("purchaseRequest", r"purchase\s*request|indent|demand"),
    ("purchaseOrder", r"purchase\s*order|\bpo\b"),
    ("stockReceiving", r"grn|stock\s*receiv\w*"),
    ("sales", r"sales?|bikri"),
    ("lab", r"lab|radiology|sample"),
    ("ipd", r"ipd|admit\w*|admission|discharge|beds?"),
    ("opd", r"opd|registration|register|appointment"),
    ("stock", r"stock|items?|medicine|dawai"),
]
_SCREENS = {
    "vendor-master": "vendor", "purchase-order": "purchaseOrder", "purchase-request": "purchaseRequest",
    "stock-receiving": "stockReceiving", "medicine-sales": "sales", "store-item-master": "stock",
    "opd-billing": "opd", "patient-registration": "opd", "doctor-consultation-new": "opd",
    "ipd-billing": "ipd", "ipd-admission": "ipd", "bed-master": "ipd", "sample-management": "lab",
    "sample-result-entry": "lab",
}


def _topic(turn: Turn, message: str, route: str) -> str:
    """From what was done, else what was asked, else (only when something was asked) the open screen."""
    if turn.dataset in _DATASETS:
        return _DATASETS[turn.dataset]
    for tool in reversed(turn.tools):
        if tool in _TOOLS:
            return _TOOLS[tool]
        for module in ("vendor", "manufacturer", "rack"):
            if module in tool:
                return module
    for topic, words in _WORDS:
        if re.search(rf"(?i)\b(?:{words})\b", message):
            return topic
    if len(message.split()) < 2:  # "hello" on a screen is not a question about it
        return ""
    screen, _, query = route.partition("?")
    if screen == "medical-store-master":
        return next((m for m in ("manufacturer", "rack") if f"tab={m}" in query), "")
    return _SCREENS.get(screen.split("/")[0], "")


def related(turn: Turn, message: str, route: str) -> list[str]:
    """Every question on the answer's topic that this user may ask, without the one just asked."""
    # a refusal has its own buttons, and a pick list is waiting for a choice
    if turn.scope != "supported" or any(c.type == "pick_list" for c in turn.components):
        return []
    asked = message.strip().rstrip("?").lower()
    return [
        text
        for right, text in TOPICS.get(_topic(turn, message, route), [])
        if turn.can(right) and right.split(".")[0] not in turn.blocked and text.rstrip("?").lower() != asked
    ]
