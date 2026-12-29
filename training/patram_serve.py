"""Serves BharatGen Patram 1.5 7B (reads documents as pictures) from a Kaggle notebook with two T4 GPUs. Made-up bills only.

Notebook settings: accelerator "GPU T4 x2", internet on. First cell:
    !pip install -q "transformers==4.57.6" accelerate einops
Second cell: this file. It prints ADDRESS and KEY. On the PC:
    HIS_BRIDGE_PORT=11520 python scripts/colab_bridge.py <ADDRESS>

It answers the OpenAI-style POST /v1/chat/completions, as the official vLLM server does, so the app needs one client for both.
The answer is always streamed: a bill takes minutes on a T4 and the tunnel cuts a silent connection after 100 seconds.

The model brings its own Python code (trust_remote_code). Nothing is run before every file matches the checksum that the
official repository publishes for the pinned revision; the files themselves come from the owner's public copy, no login.
"""

import base64
import binascii
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

OFFICIAL = "bharatgenai/Patram1.5-7B"
REVISION = "02bef1fe7f87ee19288aacca852a7314567e3d96"
COPY = "https://huggingface.co/buckets/ritikbyte/Patram1.5-7B-bucket/resolve/"
FOLDER = Path("/tmp/patram")  # /kaggle/working keeps only 20 GB
NAME = "patram"
PORT = 8000
MAX_BODY = 18 * 1024 * 1024  # a 12 MB picture in base64
MAX_NEW_TOKENS = 6000
Answer = Callable[[bytes, str, int], Iterator[str]]


def checksum(path: Path, expected: dict[str, Any]) -> bool:
    """The big files are listed with their SHA-256, the small ones with git's own SHA-1."""
    if "lfs" in expected:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            while part := file.read(1 << 22):
                digest.update(part)
        return digest.hexdigest() == expected["lfs"]["sha256"]
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == expected["blobId"]


def fetch(expected: dict[str, Any]) -> str:
    path = FOLDER / expected["rfilename"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not (path.exists() and checksum(path, expected)):
        with urllib.request.urlopen(COPY + expected["rfilename"], timeout=120) as reply, path.open("wb") as file:
            shutil.copyfileobj(reply, file, 1 << 22)
        if not checksum(path, expected):
            path.unlink()
            raise SystemExit(f"{expected['rfilename']} is not the official file: stopped, nothing was run.")
    return str(expected["rfilename"])


def download() -> None:
    listing = f"https://huggingface.co/api/models/{OFFICIAL}/revision/{REVISION}?blobs=true"
    with urllib.request.urlopen(listing, timeout=60) as reply:
        files = [f for f in json.load(reply)["siblings"] if not f["rfilename"].startswith(("assets/", "examples/"))]
    began = time.time()
    with ThreadPoolExecutor(4) as pool:
        done = list(pool.map(fetch, files))
    print(f"{len(done)} files match the official checksums ({time.time() - began:.0f}s)", flush=True)


def load() -> Answer:
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor, TextIteratorStreamer

    processor = AutoProcessor.from_pretrained(FOLDER, trust_remote_code=True)
    # a T4 has no bfloat16 unit; half precision is what it computes in fastest. HIS_DTYPE=bfloat16 is the slow, exact way.
    dtype = getattr(torch, os.environ.get("HIS_DTYPE", "float16"))
    model = AutoModelForImageTextToText.from_pretrained(
        FOLDER, trust_remote_code=True, torch_dtype=dtype, device_map="auto", max_memory={0: "11GiB", 1: "13GiB"}
    ).eval()
    first = model.get_input_embeddings().weight.device if hasattr(model.get_input_embeddings(), "weight") else "cuda:0"
    one_at_a_time = threading.Lock()

    def answer(picture: bytes, prompt: str, max_tokens: int) -> Iterator[str]:
        with one_at_a_time:
            image = Image.open(io.BytesIO(picture)).convert("RGB")
            text = processor.tokenizer.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
                tokenize=False, add_generation_prompt=True,
            )
            inputs = processor(text=text, images=[image], return_tensors="pt").to(first)
            stream = TextIteratorStreamer(processor.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=300)
            failed: list[BaseException] = []

            def work() -> None:
                try:
                    with torch.inference_mode():
                        model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, use_cache=True, streamer=stream)
                except BaseException as error:  # noqa: BLE001 - told to the reader below; a silent thread would hang it
                    failed.append(error)
                    stream.end()

            thread = threading.Thread(target=work, daemon=True)
            thread.start()
            yield from stream
            thread.join()
            torch.cuda.empty_cache()
            if failed:
                raise RuntimeError(type(failed[0]).__name__)

    print("model on", sorted({str(p.device) for p in model.parameters()}), dtype, flush=True)
    return answer


def question(body: bytes) -> tuple[bytes, str, int]:
    """(picture, prompt, most tokens) from an OpenAI-style request. Only a picture inside the request: never a web address."""
    asked = json.loads(body)
    parts = asked["messages"][-1]["content"]
    prompt = "\n".join(p["text"] for p in parts if p["type"] == "text")
    pictures = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
    if len(pictures) != 1 or not re.match(r"data:image/(jpeg|png|webp);base64,", pictures[0]):
        raise ValueError("send one picture inside the request")
    picture = base64.b64decode(pictures[0].split(",", 1)[1], validate=True)
    return picture, prompt, max(1, min(int(asked.get("max_tokens") or MAX_NEW_TOKENS), MAX_NEW_TOKENS))


def gate(key: str, answer: Answer) -> type[BaseHTTPRequestHandler]:
    class Gate(BaseHTTPRequestHandler):
        def allowed(self) -> bool:
            given = self.headers.get("Authorization", "")
            if secrets.compare_digest(given.encode(), ("Bearer " + key).encode()):
                return True
            self.send_error(401)
            return False

        def do_GET(self) -> None:
            if not self.allowed():
                return
            if self.path != "/v1/models":
                return self.send_error(404)
            data = json.dumps({"object": "list", "data": [{"id": NAME, "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            if not self.allowed():
                return
            size = int(self.headers.get("Content-Length", 0))
            if self.path != "/v1/chat/completions":
                return self.send_error(404)
            if not 0 < size <= MAX_BODY:
                return self.send_error(413)
            try:
                asked = question(self.rfile.read(size))
            except (ValueError, KeyError, TypeError, IndexError, binascii.Error):
                return self.send_error(400)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.say(None, None)  # the first byte at once: reading the picture is the slow part
            reason = "stop"
            try:
                for piece in answer(*asked):
                    self.say(piece, None)
            except Exception as error:  # noqa: BLE001 - the reader is told it failed, never what was on the bill
                print("a reading failed:", type(error).__name__, flush=True)
                reason = "error"
            self.say(None, reason)
            self.wfile.write(b"data: [DONE]\n\n")

        def say(self, piece: str | None, reason: str | None) -> None:
            delta = {} if piece is None else {"content": piece}
            chunk = {"object": "chat.completion.chunk", "model": NAME, "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.flush()

        def log_message(self, *_: object) -> None:  # nothing about a bill may reach the notebook output
            return

    return Gate


ADDRESS_PATTERN = r"https://(?!api\.)[a-z0-9.-]+\.trycloudflare\.com"  # newer ones have a .z1. part


def open_tunnel() -> str:
    if not shutil.which("cloudflared"):
        address = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        subprocess.run(["curl", "-fsSL", "-o", "/usr/local/bin/cloudflared", address], check=True)
        os.chmod("/usr/local/bin/cloudflared", 0o755)
    log = Path("/tmp/cloudflared.log")
    with log.open("w") as out:
        subprocess.Popen(["cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"], stdout=out, stderr=subprocess.STDOUT)
    for _ in range(90):
        if found := re.search(ADDRESS_PATTERN, log.read_text()):
            return found[0]
        time.sleep(1)
    raise SystemExit("No tunnel address after 90 seconds; read /tmp/cloudflared.log")


def main() -> None:
    download()
    answer = load()
    key = os.environ.get("HIS_LOCAL_KEY") or secrets.token_urlsafe(24)
    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", PORT), gate(key, answer)).serve_forever, daemon=True).start()
    print("ADDRESS:", open_tunnel())
    print("KEY:", "the one given in HIS_LOCAL_KEY" if os.environ.get("HIS_LOCAL_KEY") else key)


if __name__ == "__main__":  # also true in a notebook cell
    main()
