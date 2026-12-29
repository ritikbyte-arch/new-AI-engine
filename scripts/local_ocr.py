"""Runs the invoice OCR (PaddleOCR-VL-1.5) on this computer: POST /ocr with a picture -> {"text": ...}.

Same reading as the Colab, Kaggle and Modal servers: it runs training/colab_ocr.py, so the text is the same for the same
picture. It uses the GPU if torch finds one, else the CPU. Listens on 127.0.0.1 only, so the picture never leaves this
computer; there is no key because nothing outside it can reach the port.

The packages are not part of the his-ai server (which never loads a model); give them their own Python:
    uv venv C:\\his-ocr-venv
    uv pip install --python C:\\his-ocr-venv\\Scripts\\python.exe torch --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python C:\\his-ocr-venv\\Scripts\\python.exe "transformers>=5.0.0" accelerate pillow
    C:\\his-ocr-venv\\Scripts\\python.exe scripts\\local_ocr.py

Then send /ocr to it: HIS_BRIDGE_OCR_TARGET=http://127.0.0.1:11510 python scripts/colab_bridge.py <model address>.
"""

import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = int(os.environ.get("HIS_OCR_PORT", "11510"))
READER = Path(__file__).resolve().parent.parent / "training" / "colab_ocr.py"
MAX_BODY = 13 * 1024 * 1024  # the reader refuses anything over 12 MB; this only stops an endless upload
ROUTES: dict[str, object] = {}


def handler() -> type[BaseHTTPRequestHandler]:
    class Ocr(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            size = int(self.headers.get("Content-Length", 0))
            route = ROUTES.get(self.path)
            if route is None or size > MAX_BODY:
                status, kind, data = (404, "text/plain", b"not found") if route is None else (413, "text/plain", b"too big")
            else:
                status, kind, data = route(self.rfile.read(size))  # type: ignore[operator]
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_: object) -> None:
            pass  # a picture or its text must never reach a log

    return Ocr


def main() -> None:
    # colab_ocr.py registers its route in EXTRA_ROUTES and loads the model as it runs
    exec(compile(READER.read_text(encoding="utf-8"), str(READER), "exec"), {"EXTRA_ROUTES": ROUTES, "__name__": "colab_ocr"})  # noqa: S102 - our own file, run so both servers read pictures the same way
    print(f"OCR on this computer: POST http://127.0.0.1:{PORT}/ocr (Ctrl+C stops it)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), handler()).serve_forever()


if __name__ == "__main__":
    if not READER.exists():
        sys.exit(f"Missing {READER}")
    main()
