"""Testing only: lets AI Admin reach a model running in Google Colab through its tunnel address.

uv run python scripts/colab_bridge.py https://something.trycloudflare.com

Then on AI Admin: Local model, address http://localhost:11500/v1, and the key the Colab cell printed.
This sends the assistant's questions to Google and Cloudflare, so use it with test data only.
"""

import os
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("HIS_BRIDGE_PORT", "11500"))  # a second model is tested on another port
PASSED_ON = ("Authorization", "Content-Type", "Accept")
# Modal stops the GPU after 5 idle minutes and a cold start takes about 2.5 minutes, so a request every 4 minutes
# keeps it ready. The GPU is billed while it is up: HIS_KEEP_WARM_HOURS="8-21" (local hours, default) limits that,
# "off" turns it away. The ping carries no key and no data; Modal counts even a refused request.
PING_SECONDS = 240
# HIS_BRIDGE_OCR_TARGET=http://127.0.0.1:11510 sends /ocr to the reader running on this computer (scripts/local_ocr.py)
# while the questions still go to the model server.
OCR_TARGET = os.environ.get("HIS_BRIDGE_OCR_TARGET", "").rstrip("/")


def keep_warm_now(setting: str, hour: int) -> bool:
    """True when `hour` is inside "START-END" (END not included; "20-6" crosses midnight)."""
    try:
        start, end = (int(part) for part in setting.split("-"))
    except ValueError:
        return False
    if not (0 <= start <= 24 and 0 <= end <= 24) or start == end:
        return False
    return start <= hour < end if start < end else hour >= start or hour < end


def keep_warm(target: str) -> None:
    setting = os.environ.get("HIS_KEEP_WARM_HOURS", "8-21")
    while True:
        if keep_warm_now(setting, datetime.now().hour):
            try:
                urllib.request.urlopen(urllib.request.Request(target + "/", headers={"User-Agent": "his-ai-keep-warm"}), timeout=200)
            except urllib.error.HTTPError:
                pass  # a refusal still reached the container, which is all that was wanted
            except (urllib.error.URLError, TimeoutError):
                print("keep-warm: the model did not answer", flush=True)
        time.sleep(PING_SECONDS)


def destination(path: str, target: str, ocr_target: str) -> str:
    """Where a request goes: the picture reader if one runs on this computer, else the model server."""
    return (ocr_target if ocr_target and path == "/ocr" else target) + path


def handler(target: str) -> type[BaseHTTPRequestHandler]:
    class Forward(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.forward()

        def do_POST(self) -> None:
            self.forward()

        def forward(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0))) or None
            headers = {name: self.headers[name] for name in PASSED_ON if name in self.headers}
            headers["User-Agent"] = "his-ai-bridge"
            request = urllib.request.Request(destination(self.path, target, OCR_TARGET), data=body, headers=headers, method=self.command)
            try:
                with urllib.request.urlopen(request, timeout=240) as reply:
                    status, kind, data = reply.status, reply.headers.get("Content-Type", ""), reply.read()
            except urllib.error.HTTPError as error:
                status, kind, data = error.code, error.headers.get("Content-Type", ""), error.read()
            except (urllib.error.URLError, TimeoutError):
                status, kind, data = 502, "text/plain", b"Colab did not answer."
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Forward


def main() -> None:
    if len(sys.argv) != 2 or not sys.argv[1].startswith(("https://", "http://127.0.0.1")):
        sys.exit("Give the https address the Colab cell printed.")
    if OCR_TARGET and not OCR_TARGET.startswith("http://127.0.0.1"):
        sys.exit("HIS_BRIDGE_OCR_TARGET must be an http://127.0.0.1 address: the picture stays on this computer.")
    target = sys.argv[1].rstrip("/")
    print(f"Forwarding http://localhost:{PORT} to {target}. Ctrl+C stops it.", flush=True)
    if target.startswith("https://") and "modal.run" in target:
        hours = os.environ.get("HIS_KEEP_WARM_HOURS", "8-21")
        print(f"Keeping the model warm during local hours {hours} (HIS_KEEP_WARM_HOURS=off to stop).", flush=True)
        threading.Thread(target=keep_warm, args=(target,), daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", PORT), handler(target)).serve_forever()


if __name__ == "__main__":
    main()
