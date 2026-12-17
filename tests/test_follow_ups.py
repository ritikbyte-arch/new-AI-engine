from app.orchestration.orchestrator import Orchestrator, Request
from tests.conftest import Script, identity

VENDOR_CAPS = frozenset({"vendor.read", "vendor.create", "vendor.update"})


async def ask(engine: Orchestrator, text: str, caps: frozenset[str] = VENDOR_CAPS, route: str = ""):
    return await engine.handle(identity(caps=caps), Request(message=text, route=route))


async def test_vendor_list_offers_the_vendor_questions(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("list_vendors", {})], "Neeche list hai."]
    reply = await ask(engine, "vendor list dikhao")
    assert "Naya vendor add karo" in reply.suggestions
    assert "Vendor edit kaise karte hain?" in reply.suggestions
    assert "Vendor list dikhao" not in reply.suggestions, "the question just asked is not offered again"


async def test_only_what_the_user_may_do_is_offered(engine: Orchestrator, script: Script) -> None:
    script.steps = [[("list_vendors", {})], "Neeche list hai."]
    reply = await ask(engine, "vendor list dikhao", caps=frozenset({"vendor.read"}))
    assert "Naya vendor add karo" not in reply.suggestions
    assert "Vendor edit kaise karte hain?" not in reply.suggestions
    assert not any("purchase" in text.lower() for text in reply.suggestions)
    assert reply.suggestions


async def test_the_open_screen_gives_the_topic(engine: Orchestrator, script: Script) -> None:
    script.steps = ["Is screen par aap rack jodte hain."]
    reply = await ask(engine, "ye kya hai", caps=frozenset({"rack.read"}), route="medical-store-master?tab=rack")
    assert "Rack list dikhao" in reply.suggestions


async def test_nothing_is_offered_without_a_topic(engine: Orchestrator, script: Script) -> None:
    script.steps = ["Namaste."]
    assert (await ask(engine, "hello")).suggestions == []


async def test_hinglish_keeps_hinglish_for_a_short_follow_up(engine: Orchestrator, script: Script) -> None:
    hint = "reply in Hinglish"
    for text, expected in (("vendor band kar do", True), ("general room", True),
                           ("please show me the vendor list", False)):
        script.steps = ["ok"]
        script.seen.clear()
        await ask(engine, text)
        assert (hint in str(script.seen)) is expected, text
