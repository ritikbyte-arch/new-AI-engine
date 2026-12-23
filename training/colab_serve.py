"""Serves the fine-tuned model from a Colab GPU so AI Admin can use it. For testing with test data only.

Colab: put the .gguf in /content (Files pane, or files.upload()) or in Drive, then run this file in a cell:
    exec(open("/content/colab_serve.py").read())
It prints an address and a key. On this computer run `uv run python scripts/colab_bridge.py <address>`.
Questions travel to Google and Cloudflare, so never use it with real patient data.

Why Ollama and not another server: the model was trained on the exact prompt text Ollama builds for llama3.2
(see training/render.py), and the local computer runs the same Ollama, so both give the same answers.
"""

import glob
import os
import re
import secrets
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

# uploaded in Colab, in Drive, downloaded in a Kaggle notebook, or built into the Modal image
GGUF_GLOBS = ("/content/*.gguf", "/content/drive/MyDrive/his-finetune/*.gguf", "/kaggle/working/*.gguf", "/model/*.gguf")
NAME, BASE = (
    "his-llama",
    "llama3.2:3b",
)  # BASE lends its chat and tool format, as local-llm/Import-Model.ps1 does
OLLAMA = "http://127.0.0.1:11434"
GATE_PORT = 8000
KEY = os.environ.get("HIS_LOCAL_KEY") or secrets.token_urlsafe(24)  # Modal is given one, a notebook makes one
ENV = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434", OLLAMA_CONTEXT_LENGTH="16384", OLLAMA_KEEP_ALIVE="60m")


def run(command: str) -> None:
    subprocess.run(command, shell=True, check=True, env=ENV)


def spawn(command: list[str], log: str) -> None:
    """Runs a server in the background, its output going to a file."""
    with open(log, "w") as out:
        subprocess.Popen(command, env=ENV, stdout=out, stderr=subprocess.STDOUT)


def wait_for(url: str, seconds: int) -> bool:
    for _ in range(seconds):
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except OSError:
            time.sleep(1)
    return False


def start_ollama() -> None:
    if not shutil.which("ollama"):
        run(
            "apt-get install -y -qq zstd >/dev/null 2>&1; curl -fsSL https://ollama.com/install.sh | sh >/tmp/ollama-install.log 2>&1"
        )
    spawn(["ollama", "serve"], "/tmp/ollama.log")
    if not wait_for(OLLAMA + "/api/tags", 60):
        raise SystemExit("Ollama did not start; read /tmp/ollama.log")


def make_model() -> None:
    files = sorted(path for pattern in GGUF_GLOBS for path in glob.glob(pattern))
    if not files:
        raise SystemExit(f"No .gguf found in {GGUF_GLOBS}: upload the file first.")
    run(f"ollama pull {BASE}")
    recipe = subprocess.run(
        ["ollama", "show", BASE, "--modelfile"], env=ENV, capture_output=True, text=True, check=True
    ).stdout
    with open("/tmp/his.Modelfile", "w") as fh:
        fh.write(re.sub(r"(?m)^FROM .*$", "FROM " + files[-1], recipe))
    run(f"ollama create {NAME} -f /tmp/his.Modelfile")
    print("model:", NAME, "from", files[-1])


# extra routes a host adds next to the model's /v1/ calls (Modal adds /ocr); each takes the request body and returns
# (status, content type, bytes). They sit behind the same key.
EXTRA_ROUTES: dict[str, Callable[[bytes], tuple[int, str, bytes]]] = {}


class Gate(BaseHTTPRequestHandler):
    """Passes only the OpenAI-style /v1/ calls, and only with the key: no pulling, copying or deleting models."""

    def do_GET(self) -> None:
        self.forward()

    def do_POST(self) -> None:
        self.forward()

    def forward(self) -> None:
        given = self.headers.get("Authorization", "")
        if not secrets.compare_digest(given.encode(), ("Bearer " + KEY).encode()):
            return self.send_error(401)
        extra = EXTRA_ROUTES.get(self.path)
        if not extra and not self.path.startswith("/v1/"):
            return self.send_error(404)
        body = self.rfile.read(int(self.headers.get("Content-Length", 0))) or None
        if extra:
            try:
                status, kind, data = extra(body or b"")
            except Exception:  # noqa: BLE001 - any failure of the picture or the model: answer 500, echo nothing back
                status, kind, data = 500, "application/json", b'{"error":"read failed"}'
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        request = urllib.request.Request(
            OLLAMA + self.path, data=body, method=self.command, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=240) as reply:
                status, kind, data = reply.status, reply.headers.get("Content-Type", ""), reply.read()
        except urllib.error.HTTPError as error:
            status, kind, data = error.code, error.headers.get("Content-Type", ""), error.read()
        self.send_response(status)
        self.send_header("Content-Type", kind or "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:  # the questions must not be written to the notebook output
        return


def open_tunnel() -> str:
    if not shutil.which("cloudflared"):
        run(
            "curl -fsSL -o /usr/local/bin/cloudflared "
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
            "&& chmod +x /usr/local/bin/cloudflared"
        )
    spawn(
        ["cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{GATE_PORT}"],
        "/tmp/cloudflared.log",
    )
    for _ in range(90):
        found = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", Path("/tmp/cloudflared.log").read_text())
        if found:
            return found.group(0)
        time.sleep(1)
    raise SystemExit("No tunnel address after 90 seconds; read /tmp/cloudflared.log")


def main() -> None:
    start_ollama()
    make_model()
    Thread(target=ThreadingHTTPServer(("127.0.0.1", GATE_PORT), Gate).serve_forever, daemon=True).start()
    ADDRESS = open_tunnel()
    # load the model into the GPU now, so the first real question is not slow
    warm = urllib.request.Request(
        OLLAMA + "/api/generate",
        data=b'{"model": "%s", "prompt": "hi", "stream": false}' % NAME.encode(),
        method="POST",
    )
    urllib.request.urlopen(warm, timeout=300).read()
    print("ADDRESS:", ADDRESS)
    print("KEY:", KEY)


if __name__ == "__main__":  # also true under exec() in a notebook cell
    main()
