"""In-memory HIS connector with synthetic data, used by tests and the live eval. No real hospital data."""

import json
import zlib
from typing import Any

import httpx

from app.forms.validators import gstin_check_digit

BRANCHES = [{"id": 1, "name": "Main Branch"}, {"id": 2, "name": "City Branch"}]
PLACES: dict[str, dict[int, list[dict[str, Any]]]] = {
    "countries": {0: [{"id": 1, "name": "India"}]},
    "states": {1: [{"id": 8, "name": "Rajasthan"}, {"id": 9, "name": "Uttar Pradesh"}]},
    "districts": {
        8: [{"id": 81, "name": "Jaipur"}, {"id": 82, "name": "Jodhpur"}],
        9: [{"id": 91, "name": "Varanasi"}],
    },
    "cities": {
        81: [{"id": 811, "name": "Jaipur"}, {"id": 812, "name": "Sanganer"}],
        82: [{"id": 821, "name": "Jodhpur"}],
        91: [{"id": 911, "name": "Varanasi"}, {"id": 912, "name": "Ramnagar"}],
    },
}


# the lists of the Medical Store Item Master screen (HIS lookups/{kind}); subSubGroup is keyed by its sub group
ITEM_LOOKUPS: dict[str, Any] = {
    "subGroup": [{"id": 11, "name": "Tablets"}, {"id": 12, "name": "Syrups"}],
    "subSubGroup": {
        11: [{"id": 111, "name": "Analgesic"}, {"id": 112, "name": "Antibiotic"}],
        12: [{"id": 121, "name": "Cough"}],
    },
    "salt": [{"id": 31, "name": "Paracetamol"}, {"id": 32, "name": "Amoxicillin"}],
    "manufacturer": [
        {"id": 21, "name": "Cipla"}, {"id": 22, "name": "Sun Pharma"},
        {"id": 23, "name": "Alkem Laboratories"}, {"id": 24, "name": "Alkem Pharma"},
    ],
    "dosageForm": [{"id": 41, "name": "Tablet"}, {"id": 42, "name": "Capsule"}],
    "drugCategory": [{"id": 61, "name": "Antibiotic"}],
    "purchaseUnit": [{"id": 51, "name": "Strip"}, {"id": 52, "name": "Box"}],
}


def gstin(prefix: str = "08ABCDE1234F1Z") -> str:
    return prefix + gstin_check_digit(prefix)


def vendor(vendor_id: int, name: str, contact: str, active: int = 1, branches: str = "1") -> dict[str, Any]:
    return {
        "vendorId": vendor_id,
        "vendorName": name,
        "contactNo": contact,
        "email": "",
        "dlno": f"RJ-DL-{vendor_id}",
        "gstinNo": gstin(),
        "address": "MI Road",
        "fullAddress": "MI Road, Jaipur, Rajasthan",
        "countryId": 1,
        "stateId": 8,
        "districtId": 81,
        "cityId": 811,
        "pincode": 302001,
        "creditDays": 30,
        "mappingBranch": branches,
        "isActive": active,
        "version": f"v{vendor_id}",
    }


DATASETS = [
    {"key": "lowStock", "title": "Items below reorder level", "dated": False, "fields": [
        {"name": "itemName", "label": "Item", "group": False, "sum": False},
    ]},
    {
        "key": "itemStock",
        "title": "Item stock",
        "dated": False,
        "fields": [
            {"name": "item", "label": "Item", "group": True, "sum": False},
            {"name": "department", "label": "Department", "group": True, "sum": False},
            {"name": "currentStock", "label": "Stock", "group": False, "sum": True},
        ],
    },
    {
        "key": "pharmacySale",
        "title": "Pharmacy sales",
        "dated": True,
        "fields": [
            {"name": "storeName", "label": "Store", "group": True, "sum": False},
            {"name": "netAmount", "label": "Net amount", "group": False, "sum": True},
        ],
    },
    {
        "key": "purchaseOrder",
        "title": "Purchase orders",
        "dated": True,
        "fields": [
            {"name": "vendorName", "label": "Vendor", "group": True, "sum": False},
            {"name": "netAmount", "label": "Net amount", "group": False, "sum": True},
        ],
    }
]
REPORT = {
    "title": "Purchase orders",
    "columns": ["Vendor", "Count", "Net amount"],
    "rows": [["Sharma Medicals", "2", "300"], ["XYZ Medical Agency", "1", "300"]],
    "total": 3,
    "lines": 5,
    "sum": 600,
}


class FakeHis:
    def __init__(self) -> None:
        self.report_queries: list[dict[str, Any]] = []
        self.report_refusal = ""
        self.bodies: dict[str, str] = {}
        self.admission_problems: list[str] = []
        self.opd_problems: list[str] = []
        self.receipt_problems: list[str] = []  # item names named here are not found
        self.receipt_duplicates: list[dict[str, object]] = []  # earlier GRNs of this vendor and bill number
        self.receipt_gst: float | None = None  # the Item Master GST rate of every matched item
        self.receipt_vendor_missing = False  # the vendor on the bill is not in Vendor Master
        self.admission_rooms: dict[str, Any] = {}  # what HIS adds when the room type was not resolved
        self.datasets_extra: list[dict[str, Any]] = []
        self.reports: list[dict[str, Any] | None] = []  # per call; None means the default report
        self.vendors = [
            vendor(101, "XYZ Medical Agency", "9829011111"),
            vendor(102, "Sharma Medicals", "9829022222"),
            vendor(103, "Sharma Surgicals", "9829033333"),
            vendor(104, "Old Care Distributors", "9829044444", active=0),
        ]
        self.manufacturers = [
            {"manufacturerId": 201, "manufacturerName": "Cipla", "shortCode": "CIP", "cityCountry": "Mumbai", "isActive": 1, "version": "m201"},
            {"manufacturerId": 202, "manufacturerName": "Sun Pharma", "shortCode": "SUN", "cityCountry": "Mumbai", "isActive": 1, "version": "m202"},
        ]
        self.racks = [
            {"rackId": 301, "rackCode": "A-01", "location": "Main Store", "isActive": 1, "version": "r301"},
        ]
        self.prepared: list[dict[str, Any]] = []
        self.order_problems: list[str] = []
        self.calls: list[str] = []
        self.fail = 0  # HTTP status to answer with, 0 = healthy

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.split("/ai/v1/")[-1]
        self.calls.append(path)
        assert request.headers["authorization"].startswith("Bearer ")
        if self.fail:
            return httpx.Response(self.fail, json={"result": False, "message": "refused"})
        data: Any
        if path == "records/manufacturer":
            data = self.manufacturers
        elif path == "records/rack":
            data = self.racks
        elif path == "records/vendor":
            data = self.vendors
        elif path == "reports/datasets":
            data = DATASETS + self.datasets_extra
        elif path == "reports/query":
            self.report_queries.append(json.loads(request.content))
            if self.report_refusal:
                return httpx.Response(400, json={"result": False, "message": self.report_refusal})
            data = (self.reports.pop(0) if self.reports else None) or REPORT
        elif path == "purchase/draft":
            body = json.loads(request.content)
            data = {
                "storeType": body.get("storeType") or "Medical",
                "vendorId": 102 if body.get("vendor") else 0,
                "vendorName": "Sharma Medicals" if body.get("vendor") else "",
                "lines": []
                if self.order_problems
                else [
                    {**line, "rate": 21.5, "vendorName": body.get("vendor") or "Sharma Medicals"}
                    for line in self.order_lines(body)
                ],
                "problems": self.order_problems,
            }
        elif path == "purchase/requestDraft":
            body = json.loads(request.content)
            data = {
                "storeType": body.get("storeType") or "Medical",
                "toDeptId": 7 if body.get("toDepartment") else 0,
                "toDeptName": "Main Store" if body.get("toDepartment") else "",
                "lines": [] if self.order_problems else [{**line, "currentStock": 3} for line in self.order_lines(body)],
                "problems": self.order_problems,
            }
        elif path == "purchase/receivingDraft":
            self.bodies[path] = request.content.decode()
            body = json.loads(request.content)
            data = {
                "vendorId": 102 if body.get("vendor") and not self.receipt_vendor_missing else 0,
                "vendorName": "Sharma Medicals" if body.get("vendor") and not self.receipt_vendor_missing else "",
                "lines": [{"itemId": 501 + i, "itemName": "DOLO 650MG TAB" if i == 0 else f"ITEM {i}",
                           "expirable": 1, "lastRate": 21.5, "lastMrp": 30, "gstPer": self.receipt_gst} for i, x in enumerate(body["items"])
                          if not any(x["name"] in p for p in self.receipt_problems)],
                "problems": [
                    *([f'No vendor called "{body["vendor"]}".'] if self.receipt_vendor_missing and body.get("vendor") else []),
                    *(self.receipt_problems if any(
                        x["name"] in p for x in body["items"] for p in self.receipt_problems) else []),
                ],
                "duplicates": self.receipt_duplicates,
            }
        elif path == "opd/billDraft":
            body = json.loads(request.content)
            data = {
                "doctorId": 9 if body.get("doctor") else 0,
                "doctorName": "Dr. Sharma" if body.get("doctor") else "",
                "services": [{"serviceItemId": 801 + i, "name": name.upper(), "categoryId": 3, "subCategoryId": 1,
                              "subSubCategoryId": 1} for i, name in enumerate(body["services"])],
                "problems": self.opd_problems,
            }
        elif path == "ipd/admissionDraft":
            self.bodies[path] = request.content.decode()
            body = json.loads(request.content)
            data = {
                "doctorId": 9 if body.get("doctor") else 0, "doctorName": "Dr. Sharma" if body.get("doctor") else "",
                "roomTypeId": 3 if body.get("roomType") else 0, "roomType": "DELUXE" if body.get("roomType") else "",
                "bedId": 24 if body.get("bed") else 0, "bed": "DELUXE WARD/EMG/24" if body.get("bed") else "",
                "problems": self.admission_problems,
                **self.admission_rooms,
            }
        elif path == "branches":
            data = BRANCHES
        elif path.startswith("lookups/"):
            kind = path.split("/")[1]
            if kind not in ITEM_LOOKUPS:
                return httpx.Response(404, json={"result": False, "message": "Unknown list."})
            rows = ITEM_LOOKUPS[kind]
            data = rows.get(int(request.url.params.get("parentId", 0)), []) if isinstance(rows, dict) else rows
        elif path.startswith("places/"):
            parent = int(request.url.params.get("parentId", 0))
            data = PLACES[path.split("/")[1]].get(parent, [])
        elif path == "actions/prepare":
            body = json.loads(request.content)
            self.prepared.append(body)
            data = {
                "actionId": f"act-{len(self.prepared)}",
                "title": "Confirm vendor",
                "rows": [{"label": k, "old": None, "new": v} for k, v in body["values"].items()],
                "expiresAt": "2030-01-01T00:00:00Z",
            }
        else:
            return httpx.Response(404, json={"result": False, "message": "unknown"})
        return httpx.Response(200, json={"result": True, "message": "ok", "data": data})

    def item_name(self, asked: str) -> str:
        """The name HIS has for what was asked: "Dolo 650" is DOLO 650MG TAB, anything else is itself."""
        plain = " ".join(asked.upper().split())
        return "DOLO 650MG TAB" if not plain or ("DOLO" in plain and "1000" not in plain) else plain

    def order_lines(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        """One line for each item, as HIS does it: an item named twice keeps its last quantity."""
        packs: dict[str, int] = {}
        for item in body.get("items") or [{}]:
            packs[self.item_name(item.get("name", ""))] = item.get("qty") or 5
        return [{"itemId": 501 if name.startswith("DOLO 650") else 600 + zlib.crc32(name.encode()) % 9000,
                 "itemName": name, "unit": "Strip", "qty": qty} for name, qty in packs.items()]

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url="http://his.test/api/internal/ai/v1/", transport=httpx.MockTransport(self.handle)
        )
