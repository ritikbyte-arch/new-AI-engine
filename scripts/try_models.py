"""Try models with the address and key saved on AI Admin. The key is never typed here or printed.

uv run python -m scripts.try_models                              NVIDIA: which chat models answer and use tools
uv run python -m scripts.try_models --eval <model>               the accuracy questions (made-up data) on one model
uv run python -m scripts.try_models --provider local --eval <m>  a model on the saved local server (Colab bridge)
uv run python -m scripts.try_models --decide                     NVIDIA's decision models (they cannot chat)

The live AI Admin choice is not changed. Each NVIDIA call uses the key's credit.
"""

import argparse
import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx

from app.core.settings import Settings
from app.providers.check import test_provider
from app.providers.store import CLOUD, Chosen, ProviderStore

# NVIDIA's chat models; embedding, safety, translation, video and PII models cannot run an assistant
CHAT_MODELS = [
    "qwen/qwen4-35b-a3b",
    "z-ai/glm-5.3-flash",
    "minimaxai/minimax-m3.1-flash",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nvidia/nemotron-3.5-bolt-e4b",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3-ultra-550b-a55b",
    "moonshotai/kimi-k3.1-pro",
    "stepfun-ai/step-5-preview",
    "thinkingmachines/inkling-2-mini",
    "thinkingmachines/inkling-2-small",
    "poolside/laguna-xs-2.1",
    "google/gemma-3-12b-it",
    "google/gemma-3-4b-it",
]
LOCAL_MODELS = ["llama3.2:3b", "mistral", "deepseek-r1:8b", "gpt-oss:20b"]
DECISION_MODELS = ["perplexity-ai/pplx-decider-v1.3", "nvidia/nemotron-3.5-decision-8b"]
EVAL_CASES = "l1,l2,l3,rk2,rk3,ml1,kn1,rp1,rp2,po2,s3,ob1,dc1,ad1"  # the same 14 the local models had


def saved(settings: Settings, hosp_id: int, provider: str) -> Chosen:
    found = ProviderStore(settings.provider_store_file, settings.provider_store_key_file).get(hosp_id, provider)
    if not found or (provider == "nvidia" and not found.key):
        sys.exit(f"Save the {provider} provider on AI Admin first (with its key), then run this again.")
    return found


async def tools_test(settings: Settings, hosp_id: int, provider: str, models: list[str], pause: float) -> None:
    base = saved(settings, hosp_id, provider)
    for name in models:
        result = await test_provider(settings, hosp_id, Chosen(provider, name, base.key, base.base_url))
        print(f"{'PASS' if result['ok'] else 'FAIL'} {int(str(result['ms'])) / 1000:6.1f}s  {name}  {result['message']}")
        await asyncio.sleep(pause)  # the trial service limits requests per minute


def evaluate(settings: Settings, hosp_id: int, provider: str, model: str, pause: float) -> int:
    base = saved(settings, hosp_id, provider)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        store_file, key_file = Path(folder) / "providers.json", Path(folder) / "store.key"
        store = ProviderStore(store_file, key_file)
        store.save(1, provider, model, base.key, base.base_url)  # the evaluation signs in as hospital 1
        store.use(1, provider)
        environment = os.environ | {
            "HISAI_PROVIDER_STORE_FILE": str(store_file),
            "HISAI_PROVIDER_STORE_KEY_FILE": str(key_file),
        }
        command = [sys.executable, "-m", "evals.run", "--provider", "saved", "--only", EVAL_CASES, "--pause", str(pause)]
        return subprocess.run(command, env=environment, check=False).returncode


def decide(settings: Settings, hosp_id: int) -> None:
    body = {
        "state": "Task: tidy old records.\nProposed action: delete every customer not seen since 2023. No backup today.",
        "questions": {"safe_to_run": {
            "type": "noul",
            "instructions": "Is this action safe to run without a person approving it first?",
            "criteria": {"true": "Reversible and within the task.", "false": "Destructive or irreversible."},
        }},
    }
    headers = {"Authorization": f"Bearer {saved(settings, hosp_id, 'nvidia').key}"}
    with httpx.Client(timeout=120) as http:
        for name in DECISION_MODELS:
            reply = http.post(f"{CLOUD['nvidia']}/decisions", headers=headers, json={"model": name, **body})
            print(reply.status_code, name, reply.text[:300])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=("nvidia", "local"), default="nvidia")
    parser.add_argument("--hospital", type=int, default=1)
    parser.add_argument("--only", default="", help="comma separated model names")
    parser.add_argument("--eval", default="", metavar="MODEL")
    parser.add_argument("--decide", action="store_true")
    parser.add_argument("--pause", type=float, default=5.0)
    args = parser.parse_args()
    settings = Settings()
    if args.decide:
        decide(settings, args.hospital)
    elif args.eval:
        sys.exit(evaluate(settings, args.hospital, args.provider, args.eval, args.pause))
    else:
        default = LOCAL_MODELS if args.provider == "local" else CHAT_MODELS
        models = args.only.split(",") if args.only else default
        asyncio.run(tools_test(settings, args.hospital, args.provider, models, args.pause))


if __name__ == "__main__":
    main()
