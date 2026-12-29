"""A made-up hospital for writing training conversations. Nothing here is real data."""

import json
import random
import re
from pathlib import Path
from typing import Any

import httpx

from tests.fake_his import FakeHis, vendor
from training import world_reports

# generic medicine names with strengths: general knowledge, no brand or price data
MEDICINES = [
    "PARACETAMOL 500MG TAB", "PARACETAMOL 650MG TAB", "IBUPROFEN 400MG TAB", "DICLOFENAC 50MG TAB",
    "AMOXICILLIN 500MG CAP", "AMOXICILLIN CLAVULANATE 625MG TAB", "AZITHROMYCIN 500MG TAB", "CEFIXIME 200MG TAB",
    "CIPROFLOXACIN 500MG TAB", "METRONIDAZOLE 400MG TAB", "DOXYCYCLINE 100MG CAP", "OFLOXACIN 200MG TAB",
    "PANTOPRAZOLE 40MG TAB", "OMEPRAZOLE 20MG CAP", "RANITIDINE 150MG TAB", "ONDANSETRON 4MG TAB",
    "DOMPERIDONE 10MG TAB", "ORS POWDER SACHET", "ZINC 20MG TAB", "CETIRIZINE 10MG TAB",
    "LEVOCETIRIZINE 5MG TAB", "MONTELUKAST 10MG TAB", "SALBUTAMOL 100MCG INHALER", "BUDESONIDE 200MCG INHALER",
    "AMLODIPINE 5MG TAB", "ATENOLOL 50MG TAB", "TELMISARTAN 40MG TAB", "LOSARTAN 50MG TAB",
    "METOPROLOL 50MG TAB", "ATORVASTATIN 10MG TAB", "ROSUVASTATIN 10MG TAB", "ASPIRIN 75MG TAB",
    "CLOPIDOGREL 75MG TAB", "METFORMIN 500MG TAB", "GLIMEPIRIDE 2MG TAB", "INSULIN REGULAR 40IU VIAL",
    "LEVOTHYROXINE 50MCG TAB", "FOLIC ACID 5MG TAB", "IRON SUCROSE 100MG INJ", "VITAMIN B12 500MCG TAB",
    "CALCIUM 500MG TAB", "VITAMIN D3 60000IU CAP", "MULTIVITAMIN TAB", "PREGABALIN 75MG CAP",
    "GABAPENTIN 300MG CAP", "LEVETIRACETAM 500MG TAB", "SODIUM VALPROATE 200MG TAB", "ALPRAZOLAM 0.25MG TAB",
    "TRAMADOL 50MG CAP", "FUROSEMIDE 40MG TAB", "SPIRONOLACTONE 25MG TAB", "PREDNISOLONE 10MG TAB",
    "DEXAMETHASONE 4MG INJ", "HYDROCORTISONE 100MG INJ", "CEFTRIAXONE 1GM INJ", "CEFOTAXIME 1GM INJ",
    "GENTAMICIN 80MG INJ", "AMIKACIN 500MG INJ", "PIPERACILLIN TAZOBACTAM 4.5GM INJ", "MEROPENEM 1GM INJ",
    "NORMAL SALINE 500ML", "RINGER LACTATE 500ML", "DEXTROSE 5% 500ML", "DISTILLED WATER 10ML",
    "SURGICAL GLOVES SIZE 7", "DISPOSABLE SYRINGE 5ML", "IV CANNULA 20G", "COTTON ROLL 500GM",
    "CREPE BANDAGE 6 INCH", "SURGICAL MASK 3PLY", "BETADINE SOLUTION 100ML", "URINE BAG 2000ML",
]
VENDORS = [
    ("Aravali Medicals", "9829051001"), ("Narmada Drug House", "9829051002"), ("Vindhya Pharma Agency", "9829051003"),
    ("Kaveri Medical Stores", "9829051004"), ("Sundarban Distributors", "9829051005"),
    ("Godavari Healthcare Supplies", "9829051006"), ("Malwa Surgicals", "9829051007"),
    ("Konkan Pharma Traders", "9829051008"), ("Brahmaputra Drug Agency", "9829051009"),
    ("Mahanadi Medico", "9829051010"), ("Tapti Healthcare", "9829051011"), ("Yamuna Pharma House", "9829051012"),
]
MANUFACTURERS = [("Zenith Labs", "ZEN"), ("Orchid Remedies", "ORC"), ("Pioneer Drugs", "PIO"),
                 ("Lakeview Pharma", "LAK"), ("Crown Healthcare", "CRO"), ("Sagar Biotech", "SAG")]
RACKS = [("B-02", "Main Store"), ("B-03", "Main Store"), ("C-01", "Cold Room"), ("C-02", "Cold Room"),
         ("D-04", "Ward Store"), ("E-01", "OT Store")]
PATIENT_ROWS: dict[str, dict[str, Any]] = {
    "admittedPatient": {"title": "Admitted patients", "columns": ["Patient", "UHID", "Department"],
                        "rows": [["Zed Testperson", "T-4471", "Medicine"], ["Mira Samplewala", "T-4472", "Surgery"]]},
    "opdPatient": {"title": "OPD visits", "columns": ["Patient", "UHID", "Doctor"],
                   "rows": [["Ken Demoperson", "T-5101", "Dr. Sharma"], ["Isha Mockkumari", "T-5102", "Dr. Sharma"]]},
    "labTest": {"title": "Lab tests", "columns": ["Patient", "Test", "Stage"],
                "rows": [["Ken Demoperson", "CBC", "Sample taken"], ["Zed Testperson", "LFT", "Result entered"]]},
    "ipdBill": {"title": "Inpatient bills", "columns": ["Patient", "Bill", "Amount"],
                "rows": [["Zed Testperson", "B-9001", "12400"], ["Mira Samplewala", "B-9002", "8800"]]},
}
SEED_ITEMS = ("DOLO 650MG TAB", "DOLO 1000MG TAB")  # the item names written into the golden eval cases


def medicines() -> list[str]:
    """The built-in generic names plus any the hospital put in training/vocab/*.txt."""
    extra = [line.strip().upper() for f in sorted((Path(__file__).parent / "vocab").glob("*.txt"))
             for line in f.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
    return list(dict.fromkeys([*MEDICINES, *extra]))


def vary_items(turns: list[str], rng: random.Random) -> list[str]:
    """Swap the item names of an order seed for others, so the model learns the task and not three names."""
    pool = medicines()
    swaps = {old: rng.choice(pool) for old in SEED_ITEMS if any(old in t for t in turns)}
    return [re.sub("|".join(map(re.escape, swaps)), lambda m: swaps[m.group(0)], t) if swaps else t for t in turns]


class World(FakeHis):
    """FakeHis with more names, and drafts that keep the item names the user asked for.

    approved_for: the provider the hospital approved for patient reports; "" means none.
    full: offer the thirteen reports the real HIS has, not the eval hospital's four.
    """

    def __init__(self, approved_for: str = "", full: bool = False) -> None:
        super().__init__()
        self.full = full
        self.approved_for = approved_for
        self.empty = False  # every report comes back with no rows
        self.unclear: dict[str, list[str]] = {}  # names HIS has several items for; when set, a missing quantity is asked too
        self.vendors += [vendor(110 + i, name, phone, active=0 if i % 5 == 4 else 1)
                         for i, (name, phone) in enumerate(VENDORS)]
        self.manufacturers += [
            {"manufacturerId": 220 + i, "manufacturerName": name, "shortCode": code, "cityCountry": "Mumbai",
             "isActive": 1, "version": f"m{220 + i}"} for i, (name, code) in enumerate(MANUFACTURERS)]
        self.racks += [{"rackId": 320 + i, "rackCode": code, "location": place, "isActive": 1, "version": f"r{320 + i}"}
                       for i, (code, place) in enumerate(RACKS)]
        self.datasets_extra = [
            {"key": key, "title": rows["title"], "dated": key in ("opdPatient", "labTest"), "patient": True,
             "approvedProvider": approved_for, "fields": []} for key, rows in PATIENT_ROWS.items()]

    def item_name(self, asked: str) -> str:
        """HIS has every item the user names, under that name."""
        return " ".join(asked.upper().split()) or super().item_name(asked)

    def questions(self, items: list[dict[str, Any]]) -> list[str]:
        """What HIS asks back before it fills the order screen, in its own words."""
        asked = [f'Which item is "{i["name"]}"? {", ".join(self.unclear[i["name"].upper()])}' for i in items if i["name"].upper() in self.unclear]
        none = [self.item_name(i["name"]) for i in items if not i.get("qty")]
        return asked + ([f"How many packs of {', '.join(none)}?"] if none else [])

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.split("/ai/v1/")[-1]
        if self.full and path == "reports/datasets" and not self.fail:
            data = [{**d, "approvedProvider": self.approved_for} if d["patient"] else d for d in world_reports.FULL_DATASETS]
            return httpx.Response(200, json={"result": True, "message": "ok", "data": data})
        if path == "reports/query":
            body = json.loads(request.content)
            report = world_reports.run(body, [v for v, _ in VENDORS], MEDICINES) if self.full else None
            if report and self.empty:
                report = {**report, "rows": [], "total": 0, "lines": 0}
                report.pop("sum", None)
            if report:
                self.report_queries.append(body)
                return httpx.Response(200, json={"result": True, "message": "ok", "data": report})
            rows = PATIENT_ROWS.get(body.get("dataset"))
            if rows:
                self.report_queries.append(body)
                data = {**rows, "total": len(rows["rows"]), "lines": len(rows["rows"]), "patient": True}
                return httpx.Response(200, json={"result": True, "message": "ok", "data": data})
        draft = path in ("purchase/draft", "purchase/requestDraft")
        if draft and self.unclear:
            self.order_problems = self.questions(json.loads(request.content).get("items") or [])
        reply = super().handle(request)
        if draft and reply.status_code == 200:  # the vendor or department the user named, not always the same one
            asked, data = json.loads(request.content), reply.json()["data"]
            if vendor_name := asked.get("vendor"):
                data["vendorName"] = vendor_name
                data["vendorId"] = next((v["vendorId"] for v in self.vendors if v["vendorName"].lower() == vendor_name.lower()), data["vendorId"])
            if asked.get("toDepartment"):
                data["toDeptName"] = asked["toDepartment"]
            return httpx.Response(200, json={"result": True, "message": "ok", "data": data})
        if path == "purchase/receivingDraft" and reply.status_code == 200:
            body = json.loads(request.content)
            data = reply.json()["data"]
            for line, asked in zip(data["lines"], body.get("items") or [], strict=False):
                line["itemName"] = re.sub(r"\s+", " ", str(asked.get("name") or line["itemName"])).strip().upper()
            return httpx.Response(200, json={"result": True, "message": "ok", "data": data})
        return reply
