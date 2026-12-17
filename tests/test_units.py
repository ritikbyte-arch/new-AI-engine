import time
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from app.agents.data_agent import record_card
from app.core.security import InvalidToken, verify_token
from app.core.settings import Settings
from app.forms import validators as v
from app.forms.form import Draft, label_branches
from app.forms.matching import match
from app.forms.module import modules
from app.knowledge.search import search
from app.privacy.masking import Masker, redact
from app.providers.models import approved
from app.tools.his_client import CircuitBreaker, HisClient
from tests.fake_his import FakeHis, gstin


def keys() -> tuple[bytes, str]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    public = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return private, public.decode()


def claims(**over: Any) -> dict[str, Any]:
    base = {
        "iss": "HISWEBAPI",
        "aud": "his-ai",
        "exp": int(time.time()) + 60,
        "userId": "7",
        "hospId": "1",
        "branchId": "1",
        "roleId": "3",
        "permissionVersion": "abc",
        "caps": "vendor.read",
    }
    return {**base, **over}


def test_token_roundtrip_and_rejections() -> None:
    private, public = keys()
    settings = Settings(_env_file=None)
    good = verify_token(jwt.encode(claims(), private, "RS256"), settings, public)
    assert good.user_id == 7 and good.capabilities == {"vendor.read"}
    for bad in (
        claims(aud="HISWEBAPI_Users"),
        claims(exp=int(time.time()) - 5),
        claims(iss="someone"),
    ):
        with pytest.raises(InvalidToken):
            verify_token(jwt.encode(bad, private, "RS256"), settings, public)
    with pytest.raises(InvalidToken):
        verify_token(jwt.encode(claims(), "x" * 40, "HS256"), settings, public)


def test_validators() -> None:
    assert v.phone("+91 98290-12345").value == "9829012345"
    assert not v.phone("98290").ok
    assert v.gstin(gstin().lower()).ok
    wrong = gstin()[:-1] + ("0" if gstin()[-1] != "0" else "1")
    assert not v.gstin(wrong).ok
    assert v.status("band").value == "0"
    assert not v.credit_days("400").ok


def test_masking_is_stable_and_reversible() -> None:
    masker = Masker()
    masked = masker.mask("call 9829012345 or 9829012345, a@b.com, UHID: AB12345")
    assert masked.count("[PHONE_1]") == 2 and "[EMAIL_1]" in masked and "AB12345" not in masked
    assert masker.unmask("[PHONE_1]") == "9829012345"
    assert "9829012345" not in redact("9829012345")


def test_knowledge_search() -> None:
    assert "GSTIN" in search("GSTIN invalid error")[0].title
    assert search("zzqq") == []


def test_only_approved_providers_with_keys_are_used() -> None:
    settings = Settings(
        _env_file=None, gemini_api_key="g", openai_api_key="o", tenant_providers={"5": ["openai"]}
    )
    assert approved(settings, 1) == ["gemini", "openai"]
    assert approved(settings, 5) == ["openai"]
    assert approved(Settings(_env_file=None), 1) == []


def test_name_match_ignores_filler_words() -> None:
    names = ["XYZ Medical Agency", "Sharma Medicals", "Sharma Surgicals", "Global Suppliers"]

    def found(query: str) -> list[str]:
        return match(query, names, str)[0]

    assert found("xyz suplier") == ["XYZ Medical Agency"]
    assert found("sharma ji ka vendor") == ["Sharma Medicals", "Sharma Surgicals"]
    assert found("Global Suppliers") == ["Global Suppliers"]
    assert found("vendor") == []
    assert found("XYZ dawai wale") == ["XYZ Medical Agency"]


def test_record_card_drops_empty_address_parts() -> None:
    card = record_card(modules()["vendor"], {"vendorName": "X", "fullAddress": "12 Lab Market, Noida 201301, , , , ", "isActive": 1})
    assert [r.value for r in card.rows] == ["12 Lab Market, Noida 201301"]


async def test_branch_ids_are_shown_as_names() -> None:
    fake = FakeHis()
    async with fake.client() as http:
        draft = Draft()
        draft.put("mappingBranch", "1,2,9")
        await label_branches(draft, HisClient(http, CircuitBreaker(), "t", "c"))
    assert draft.values["mappingBranch"] == "1,2,9"
    assert draft.labels["mappingBranch"] == "Main Branch, City Branch, 9"
