"""The report catalogue the real HIS offers (HisWebApi/Services/AiAssistant/AiReports.cs), with made-up rows.

The eval hospital (tests/fake_his.py) has four reports; the real one has thirteen. A model trained on four met the other
nine for the first time in production. Field names and titles follow HIS; every row, count and amount is made up.
"""

import zlib
from typing import Any

_STORES = ("Main Pharmacy", "OPD Pharmacy", "ICU Store", "Ward Store")


def _fields(*names: str) -> list[dict[str, Any]]:
    """"vendorName:g" can be grouped by, "netAmount:s" can be added up."""
    out = []
    for name in names:
        field, _, mark = name.partition(":")
        out.append({"name": field, "label": field, "group": mark == "g", "sum": mark == "s"})
    return out


def _set(key: str, title: str, fields: list[dict[str, Any]], dated: bool = False, patient: bool = False) -> dict[str, Any]:
    return {"key": key, "title": title, "dated": dated, "patient": patient, "fields": fields}


FULL_DATASETS = [
    _set("storeItem", "Store items", _fields("name", "subGroup:g", "manufacturerName:g", "saltName:g", "drugSchedule:g", "rackCode:g",
                                             "reorderLevel", "isActive:g")),
    _set("purchaseOrder", "Purchase orders", _fields("poNo", "poDate", "vendorName:g", "storeType:g", "status:g", "netAmount:s", "itemCount:s"), dated=True),
    _set("stockReceiving", "Goods received (GRN)", _fields("receivingNo", "grnDate", "vendorName:g", "storeName:g", "invoiceNo", "status:g",
                                                           "netAmount:s", "itemCount:s"), dated=True),
    _set("purchaseRequest", "Purchase requests", _fields("purchaseRequestNo", "prDate", "fromDeptName:g", "toDeptName:g", "status:g",
                                                         "totalAmount:s", "itemCount:s"), dated=True),
    _set("itemStock", "Item stock", _fields("item:g", "department:g", "currentStock:s")),
    _set("pharmacySale", "Pharmacy sales", _fields("billNo", "billDate:g", "patientType:g", "storeName:g", "totalItems:s", "netAmount:s",
                                                   "paidAmount:s", "balanceAmount:s"), dated=True),
    _set("todayActivity", "Today's activity", _fields("area:g", "measure", "value")),
    _set("lowStock", "Items below reorder level", _fields("itemName", "storeType:g", "branchStock", "reorderLevel", "maxLevel", "qty", "vendorName:g")),
    _set("availableBeds", "Available beds", _fields("type:g", "ward:g", "bed", "gender:g")),
    _set("opdPatient", "OPD patients", _fields("patientName", "uhid", "appNo", "visitDate:g", "gender:g", "doctor:g", "visitType:g", "consultation:g"),
         dated=True, patient=True),
    _set("labTest", "Lab tests", _fields("patientName", "uhid", "labNo", "test:g", "billDate:g", "patientType:g", "stage:g"), dated=True, patient=True),
    _set("ipdBill", "IPD bills of current inpatients", _fields("patientName", "uhid", "ipdNo", "doctor:g", "department:g", "billingType:g",
                                                               "billAmount:s", "advance:s", "balance:s"), patient=True),
    _set("admittedPatient", "Admitted patients", _fields("patientName", "uhid", "ipdNo", "bedNo", "admissionDate:g", "gender:g", "doctor:g",
                                                         "department:g", "billingType:g"), patient=True),
]
_BY_KEY = {d["key"]: d for d in FULL_DATASETS}

TODAY = {"OPD visits": 42, "Admissions": 6, "Discharges": 4, "Lab samples": 87, "Lab results": 73, "Collection": 128450}
BEDS = (("General", "Ward A", "G-04", "Male"), ("General", "Ward B", "G-11", "Female"), ("ICU", "ICU 1", "I-02", "Any"),
        ("Private", "Floor 2", "P-07", "Any"), ("Deluxe", "Floor 3", "D-01", "Any"))


def stock_of(item: str) -> int:
    """The same made-up stock for the same item every time, so a written answer can name it."""
    return 100 + zlib.crc32(item.strip().upper().encode()) % 880


def _amount(name: str) -> int:
    return 1000 + zlib.crc32(name.encode()) % 90_000


def run(body: dict[str, Any], vendors: list[str], items: list[str]) -> dict[str, Any] | None:
    """The report HIS would send back for this query, or None for a dataset this file has no rows for."""
    key, filters = body.get("dataset", ""), body.get("filters") or []
    if key not in _BY_KEY or _BY_KEY[key]["patient"]:
        return None
    wanted = {f["field"]: str(f["value"]) for f in filters}
    title, total_of = _BY_KEY[key]["title"], body.get("sumField") or ""
    if body.get("groupBy"):
        names = {"vendorName": vendors[:5], "department": list(_STORES), "storeName": list(_STORES), "patientType": ["IPD", "OPD", "Walk in"],
                 "fromDeptName": ["ICU", "Ward A", "OT"], "type": ["General", "ICU", "Private"], "ward": ["Ward A", "Ward B", "ICU 1"],
                 "status": ["Saved", "Approved"], "item": items[:5]}.get(body["groupBy"], ["Group A", "Group B"])
        columns = [body["groupBy"], "Count", *([total_of] if total_of else [])]
        rows = [[n, str(2 + i), *([str(_amount(n))] if total_of else [])] for i, n in enumerate(names)]
        return _reply(title, columns, rows, sum(_amount(n) for n in names) if total_of else None)
    if key == "itemStock":
        found = [wanted["item"].upper()] if "item" in wanted else items[:6]
        rows = [[n, wanted.get("department", _STORES[0]), str(stock_of(n))] for n in found]
        return _reply(title, ["Item", "Department", "Stock"], rows, sum(stock_of(n) for n in found) if total_of else None)
    if key == "todayActivity":
        return _reply(title, ["Area", "Measure", "Value"], [["Hospital", name, str(value)] for name, value in TODAY.items()])
    if key == "availableBeds":
        rows = [list(b) for b in BEDS if wanted.get("type", "").lower() in b[0].lower() and wanted.get("gender", b[3]).lower() in (b[3].lower(), "any")]
        return _reply(title, ["Type", "Ward", "Bed", "Gender"], rows)
    if key == "lowStock":
        rows = [[n, "Medical", str(i), "50", "200", str(200 - i), vendors[i % len(vendors)]] for i, n in enumerate(items[8:13])]
        return _reply(title, ["Item", "Store", "Stock", "Reorder level", "Max level", "Suggested packs", "Last vendor"], rows)
    if key == "storeItem":
        return _reply(title, ["Item", "Group", "Schedule"], [[n, "Tablets", wanted.get("drugSchedule", "H")] for n in items[:6]])
    names = [wanted["vendorName"]] if "vendorName" in wanted else vendors[:4]
    rows = [[f"{key[:2].upper()}-{101 + i}", "2026-12-20", n, str(_amount(n))] for i, n in enumerate(names)]
    return _reply(title, ["No", "Date", "Party", "Amount"], rows, sum(_amount(n) for n in names) if total_of else None)


def _reply(title: str, columns: list[str], rows: list[list[str]], total: int | None = None) -> dict[str, Any]:
    return {"title": title, "columns": columns, "rows": rows, "total": len(rows), "lines": len(rows), **({"sum": total} if total is not None else {})}
