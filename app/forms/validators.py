"""Value checks in code: the model never decides validity. HIS validates again on save."""

import re
from dataclasses import dataclass
from decimal import Decimal

_GST_STATES = set(range(1, 39)) | {97, 99}
_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GSTIN = re.compile(r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]")


@dataclass(frozen=True)
class Check:
    ok: bool
    value: str = ""
    message: str = ""


def phone(raw: str) -> Check:
    digits = re.sub(r"[\s()+-]", "", raw)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if re.fullmatch(r"[1-9]\d{9}", digits) and len(set(digits)) > 1:
        return Check(True, digits)
    return Check(False, message="Contact Number needs exactly 10 digits, e.g. 9829012345.")


def email(raw: str) -> Check:
    value = raw.strip()
    if len(value) <= 100 and re.fullmatch(r"[^@\s<>]+@[^@\s<>]+\.[A-Za-z]{2,}", value):
        return Check(True, value)
    return Check(False, message="Email looks wrong, e.g. accounts@vendor.com.")


def gstin_check_digit(first14: str) -> str:
    total, factor = 0, 1
    for char in first14:
        product = _CHARSET.index(char) * factor
        total += product // 36 + product % 36
        factor = 2 if factor == 1 else 1
    return _CHARSET[(36 - total % 36) % 36]


def gstin(raw: str) -> Check:
    value = raw.replace(" ", "").upper()
    if len(value) != 15:
        return Check(False, message="A GSTIN has exactly 15 characters.")
    if not _GSTIN.fullmatch(value) or int(value[:2]) not in _GST_STATES:
        return Check(False, message="This is not a valid GSTIN format (state code, PAN, Z, check digit).")
    if value[14] != gstin_check_digit(value[:14]):
        return Check(False, message="The GSTIN check digit (last character) does not match. Please re-check it.")
    return Check(True, value)


def pincode(raw: str) -> Check:
    value = raw.strip()
    if re.fullmatch(r"[1-9]\d{5}", value):
        return Check(True, value)
    return Check(False, message="PinCode is 6 digits, e.g. 302001.")


def credit_days(raw: str) -> Check:
    value = raw.strip()
    if value.isascii() and value.isdigit() and 0 <= int(value) <= 365:
        return Check(True, str(int(value)))
    return Check(False, message="Credit Days must be a whole number from 0 to 365.")


def status(raw: str) -> Check:
    word = raw.strip().lower()
    if word in {"active", "activate", "chalu", "enable", "1", "true", "सक्रिय"}:
        return Check(True, "1")
    if word in {"inactive", "deactivate", "band", "disable", "0", "false", "निष्क्रिय"}:
        return Check(True, "0")
    return Check(False, message="Status is Active or Inactive.")


def text(raw: str, limit: int, label: str) -> Check:
    value = " ".join(raw.split())
    if not value:
        return Check(False, message=f"{label} is empty.")
    if len(value) > limit:
        return Check(False, message=f"{label} can have at most {limit} characters.")
    return Check(True, value)


def yes_no(raw: str) -> Check:
    word = raw.strip().lower()
    if word in {"yes", "y", "haan", "han", "ha", "1", "true", "हाँ", "हां"}:
        return Check(True, "1")
    if word in {"no", "n", "nahi", "nahin", "na", "0", "false", "नहीं"}:
        return Check(True, "0")
    return Check(False, message="This is a Yes or No field.")


def gst_percent(raw: str) -> Check:
    """12, "12%", "2.50": a percentage of 0 to 100 with at most two decimals, written without trailing zeros."""
    word = raw.strip().rstrip("%").strip()
    if re.fullmatch(r"\d{1,3}(\.\d{1,2})?", word) and Decimal(word) <= 100:
        return Check(True, format(Decimal(word).normalize(), "f"))
    return Check(False, message="GST is a percentage from 0 to 100 with at most 2 decimals, e.g. 12.")


def packing(raw: str) -> Check:
    value = raw.strip()
    if value.isascii() and value.isdigit() and 1 <= int(value) <= 99999:
        return Check(True, str(int(value)))
    return Check(False, message="Packing / Conversion Factor must be a whole number from 1 to 99999, e.g. 10.")


def snomed(raw: str) -> Check:
    value = raw.strip()
    if value.isascii() and value.isdigit() and len(value) <= 20:
        return Check(True, value)
    return Check(False, message="SNOMED-CT Code can only have digits (at most 20).")


def choice(raw: str, options: list[str], label: str) -> Check:
    """One entry of a fixed list on the screen, however it was typed (case, a part of the name)."""
    wanted = " ".join(raw.lower().split())
    names = {" ".join(o.lower().split()): o for o in options}
    if wanted in names:
        return Check(True, names[wanted])
    near = [o for o in options if wanted and wanted in " ".join(o.lower().split())]
    if len(near) == 1:
        return Check(True, near[0])
    return Check(False, message=f"{label} must be one of: {', '.join(options)}.")
