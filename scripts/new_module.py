"""Writes a draft module file from a HIS request DTO, disabled until a developer reviews it.

uv run python scripts/new_module.py ../HisWebApi/DTO/StoreDTO.cs CreateUpdateSaltNameMasterRequest salt
"""

import json
import re
import sys
from pathlib import Path

PROPERTY = re.compile(r"((?:\s*\[[^\n]*\]\s*)*)public\s+([\w?<>]+)\s+(\w+)\s*\{\s*get;")


def camel(name: str) -> str:
    return name[0].lower() + name[1:]


def draft(source: str, class_name: str, key: str) -> dict[str, object]:
    body = re.search(rf"class {class_name}\b[^{{]*\{{(.*?)\n    \}}", source.replace("\r\n", "\n"), re.DOTALL)
    if not body:
        raise SystemExit(f"Class {class_name} was not found")
    id_field, fields = f"{key}Id", []
    for attributes, _type, name in PROPERTY.findall(body.group(1)):
        if camel(name).lower() == id_field.lower():
            id_field = camel(name)
            continue
        field: dict[str, object] = {
            "key": camel(name),
            "label": re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name),
            "required": "[Required" in attributes,
        }
        if length := re.search(r"StringLength\((\d+)", attributes):
            field["maxLength"] = int(length.group(1))
        if name == "IsActive":
            field |= {"label": "Status", "check": "status"}
        fields.append(field)
    name_field = next((str(f["key"]) for f in fields if str(f["key"]).endswith("Name")), "")
    return {
        "key": key,
        "enabled": False,
        "noun": key,
        "screenTitle": f"{key.title()} Master",
        "screen": "REVIEW",
        "formId": f"{key}Form",
        "idField": id_field,
        "nameField": name_field,
        "pick": {"field": name_field, "empty": "-"},
        "columns": [[key.title(), name_field]],
        "card": [[f["label"], f["key"]] for f in fields if f["key"] not in (name_field, "isActive")],
        "fields": fields,
    }


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    dto, class_name, key = sys.argv[1:]
    target = Path(__file__).resolve().parent.parent / "registry" / "modules" / f"{key}.json"
    if target.exists():
        raise SystemExit(f"{target} already exists")
    result = draft(Path(dto).read_text(encoding="utf-8-sig"), class_name, key)
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {target} (enabled=false). Review labels, screen and columns before enabling.")
