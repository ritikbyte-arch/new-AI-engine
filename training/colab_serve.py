"""Serves the fine-tuned model from a Colab GPU so AI Admin can use it. For testing with test data only.

Colab: put the .gguf in /content (Files pane, or files.upload()) or in Drive, then run this file in a cell:
    exec(open("/content/colab_serve.py").read())
It prints an address and a key. On this computer run `uv run python scripts/colab_bridge.py <address>`.
Questions travel to Google and Cloudflare, so never use it with real patient data.

A Jupyter server without a GPU or administrator rights works too, only slower: put this file and the .gguf in the home
folder and run  exec(open("colab_serve.py").read())  there. Programs go to ~/.his-ai, and the key is kept there too, so it
stays the same after a restart (the address changes).

Which model (set before running; the name AI Admin asks for stays the same):
    HIS_MODEL_BASE=qwen3.5:9b   a public model from ollama.com/library instead of our file
    HIS_GGUF=v41                which of our files, by a part of its name (empty: the last by name)
    HIS_NO_THINKING=1           a "thinking" model answers at once, as the assistant expects

Why Ollama and not another server: the model was trained on the exact prompt text Ollama builds for llama3.2
(see training/render.py), and the local computer runs the same Ollama, so both give the same answers.
"""

import glob
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

# uploaded in Colab, in Drive, downloaded in a Kaggle notebook, or built into the Modal image
GGUF_GLOBS = ("/content/*.gguf", "/content/drive/MyDrive/his-finetune/*.gguf", "/kaggle/input/**/*.gguf", "/kaggle/working/*.gguf", "/model/*.gguf",
              os.path.expanduser("~/*.gguf"), os.path.expanduser("~/his-ai/*.gguf"))
NAME = os.environ.get("HIS_SERVE_AS") or "his-llama"
BASE = "llama3.2:3b"  # lends its chat and tool format to our file, as local-llm/Import-Model.ps1 does
MODEL_BASE = os.environ.get("HIS_MODEL_BASE", "").strip()
WHICH_GGUF = os.environ.get("HIS_GGUF", "").strip()
NO_THINKING = os.environ.get("HIS_NO_THINKING", "") == "1"
OLLAMA = "http://127.0.0.1:11434"
GATE_PORT = int(os.environ.get("HIS_GATE_PORT", "8000"))  # another port when a second model runs in the same notebook
TUNNEL_LOG = f"/tmp/cloudflared-{GATE_PORT}.log"
KEY = os.environ.get("HIS_LOCAL_KEY") or secrets.token_urlsafe(24)  # Modal is given one, a notebook makes one
HOME = Path.home() / ".his-ai"  # where programs and the key go when we are not the administrator
IS_ADMIN = getattr(os, "geteuid", lambda: 0)() == 0
if not IS_ADMIN and str(HOME / "bin") not in os.environ.get("PATH", ""):
    os.environ["PATH"] = str(HOME / "bin") + os.pathsep + os.environ.get("PATH", "")
ENV = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434", OLLAMA_CONTEXT_LENGTH="16384", OLLAMA_KEEP_ALIVE="60m")
OLLAMA_RELEASE = "https://github.com/ollama/ollama/releases/download/v0.40.23/"  # the version local-llm runs
QUIET_SECONDS = 30  # the tunnel cuts a connection that is silent for 100 seconds; without a GPU an answer can take longer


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


def cpu_limit(root: Path = Path("/sys/fs/cgroup")) -> int | None:
    """How many processors this notebook may use. A shared computer reports all of its own (16), but gives us fewer (3);
    using more threads than that makes the model many times slower."""
    try:
        if (root / "cpu.max").exists():
            quota, period = (root / "cpu.max").read_text().split()
        else:
            quota, period = ((root / "cpu" / f"cpu.cfs_{name}_us").read_text() for name in ("quota", "period"))
        return max(1, int(quota) // int(period)) if int(quota) > 0 else None
    except (OSError, ValueError):  # not limited ("max"), or not a container
        return None


def saved_key(path: Path) -> str:
    """The key made the first time, so AI Admin does not need a new one after every restart."""
    if not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as fh:
            fh.write(secrets.token_urlsafe(24))
    return path.read_text().strip()


def wanted(name: str) -> bool:
    """Leaves out the graphics card files, which are most of the download."""
    return not any(part.startswith(("cuda", "rocm", "vulkan", "mlx", "jetpack")) for part in Path(name).parts)


def install_ollama_for_me() -> None:
    """The official install script needs administrator rights; this unpacks the same release into our own folder."""
    try:
        import zstandard
    except ImportError:
        run(f'"{sys.executable}" -m pip install -q zstandard')
        import zstandard

    name = "ollama-linux-amd64.tar.zst"
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    packed = Path("/tmp") / name
    print("Downloading Ollama (1.8 GB, first time only)...", flush=True)
    run(f"curl -fsSL --retry 3 -o {packed} {OLLAMA_RELEASE}{name}")
    sums = urllib.request.urlopen(OLLAMA_RELEASE + "sha256sum.txt", timeout=60).read().decode()
    official = next(line.split()[0] for line in sums.splitlines() if line.endswith(name))
    with open(packed, "rb") as fh:
        if hashlib.file_digest(fh, "sha256").hexdigest() != official:
            raise SystemExit("The Ollama download does not match its official checksum; run the cell again.")
    with (
        open(packed, "rb") as fh,
        zstandard.ZstdDecompressor().stream_reader(fh) as plain,
        tarfile.open(fileobj=plain, mode="r|") as archive,
    ):
        for member in archive:
            if wanted(member.name):
                archive.extract(member, HOME, filter="data")
    packed.unlink()


def start_ollama() -> None:
    if not shutil.which("ollama") and not IS_ADMIN:
        install_ollama_for_me()
    elif not shutil.which("ollama"):
        run(
            "(apt-get update -qq; apt-get install -y -qq zstd) >/dev/null 2>&1; curl -fsSL https://ollama.com/install.sh | sh >/tmp/ollama-install.log 2>&1"
        )
    spawn(["ollama", "serve"], "/tmp/ollama.log")
    if not wait_for(OLLAMA + "/api/tags", 60):
        raise SystemExit("Ollama did not start; read /tmp/ollama.log")


def recipe(base: str, gguf: str, threads: int | None) -> str:
    """The base model's own chat format, with our weights."""
    text = re.sub(r"(?m)^FROM .*$", lambda _: "FROM " + gguf, base)
    return text.rstrip("\n") + "\n" + (f"PARAMETER num_thread {threads}\n" if threads else "")


def public_recipe(base: str, threads: int | None) -> str:
    """A public model keeps its own chat and tool format."""
    return f"FROM {base}\n" + (f"PARAMETER num_thread {threads}\n" if threads else "")


def find_gguf(patterns: tuple[str, ...], which: str) -> str:
    files = sorted(path for pattern in patterns for path in glob.glob(pattern, recursive=True))
    chosen = [path for path in files if which in os.path.basename(path)]
    if not chosen:
        raise SystemExit(f"No .gguf with '{which}' in its name in {patterns}: found {files}. Upload the file first.")
    return chosen[-1]


def make_model() -> None:
    threads = None if shutil.which("nvidia-smi") else cpu_limit()
    if MODEL_BASE:
        source, text = MODEL_BASE, public_recipe(MODEL_BASE, threads)
        run(f"ollama pull {shlex.quote(MODEL_BASE)}")
    else:
        source = find_gguf(GGUF_GLOBS, WHICH_GGUF)
        run(f"ollama pull {BASE}")
        base = subprocess.run(
            ["ollama", "show", BASE, "--modelfile"], env=ENV, capture_output=True, text=True, check=True
        ).stdout
        text = recipe(base, source, threads)
    with open("/tmp/his.Modelfile", "w") as fh:
        fh.write(text)
    run(f"ollama create {shlex.quote(NAME)} -f /tmp/his.Modelfile")
    print("model:", NAME, "from", source)


def without_thinking(path: str, body: bytes | None) -> bytes | None:
    """The assistant wants the answer, not the model's thoughts first: they cost a minute and fill the reply limit."""
    if not (NO_THINKING and body and path == "/v1/chat/completions"):
        return body
    try:
        return json.dumps({**json.loads(body), "reasoning_effort": "none"}).encode()
    except (ValueError, TypeError):
        return body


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
        body = without_thinking(self.path, body)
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
        box: Queue[tuple[int, str, bytes]] = Queue(1)
        Thread(target=lambda: box.put(self.ask(body)), daemon=True).start()
        try:
            status, kind, data = box.get(timeout=QUIET_SECONDS)
        except Empty:
            return self.answer_late(box, body)
        self.send_response(status)
        self.send_header("Content-Type", kind or "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def ask(self, body: bytes | None) -> tuple[int, str, bytes]:
        request = urllib.request.Request(
            OLLAMA + self.path, data=body, method=self.command, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=240) as reply:
                return reply.status, reply.headers.get("Content-Type", ""), reply.read()
        except urllib.error.HTTPError as error:
            return error.code, error.headers.get("Content-Type", ""), error.read()
        except OSError:  # not running, or no answer in time
            return 502, "application/json", b'{"error":{"message":"the model did not answer"}}'

    def answer_late(self, box: "Queue[tuple[int, str, bytes]]", body: bytes | None) -> None:
        """Sends an empty line now and then until the answer is ready; both JSON and event streams ignore empty lines."""
        try:
            streamed = bool(json.loads(body or b"{}").get("stream"))
        except (ValueError, AttributeError):
            streamed = False
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if streamed else "application/json")
        self.end_headers()
        try:
            while True:
                self.wfile.write(b"\n")
                self.wfile.flush()
                try:
                    self.wfile.write(box.get(timeout=QUIET_SECONDS)[2])
                    return
                except Empty:
                    continue
        except ConnectionError:  # the asker gave up
            return

    def log_message(self, *args: object) -> None:  # the questions must not be written to the notebook output
        return


ADDRESS_PATTERN = r"https://(?!api\.)[a-z0-9.-]+\.trycloudflare\.com"  # newer ones have a .z1. part


def open_tunnel() -> str:
    if not shutil.which("cloudflared"):
        program = "/usr/local/bin/cloudflared" if IS_ADMIN else str(HOME / "bin" / "cloudflared")
        Path(program).parent.mkdir(parents=True, exist_ok=True)
        run(
            f"curl -fsSL -o {program} "
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
            f"&& chmod +x {program}"
        )
    spawn(
        ["cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{GATE_PORT}"],
        TUNNEL_LOG,
    )
    for _ in range(90):
        found = re.search(ADDRESS_PATTERN, Path(TUNNEL_LOG).read_text())
        if found:
            return found.group(0)
        time.sleep(1)
    raise SystemExit(f"No tunnel address after 90 seconds; read {TUNNEL_LOG}")


def reachable(address: str) -> bool:
    """True when the address answers from outside (401: our gate, asking for the key)."""
    request = urllib.request.Request(address + "/v1/models", headers={"User-Agent": "his-ai-check"})
    for _ in range(20):
        try:
            urllib.request.urlopen(request, timeout=10)
        except urllib.error.HTTPError as error:
            if error.code == 401:
                return True
        except OSError:
            pass
        time.sleep(3)
    return False


def main() -> None:
    global KEY
    if not os.environ.get("HIS_LOCAL_KEY"):
        KEY = saved_key(HOME / "key")
    start_ollama()
    make_model()
    Thread(target=ThreadingHTTPServer(("127.0.0.1", GATE_PORT), Gate).serve_forever, daemon=True).start()
    ADDRESS = open_tunnel()
    # load the model now, so the first real question is not slow, and measure how fast it reads and writes
    ask = {"model": NAME, "prompt": "Vendor list, stock and bills. " * 60 + "\nSay hello.", "stream": False, "options": {"num_predict": 40}}
    if NO_THINKING:
        ask["think"] = False
    warm = urllib.request.Request(OLLAMA + "/api/generate", data=json.dumps(ask).encode(), method="POST")
    took = json.loads(urllib.request.urlopen(warm, timeout=300).read())
    reads = took["prompt_eval_count"] / (took["prompt_eval_duration"] / 1e9)
    writes = took["eval_count"] / (took["eval_duration"] / 1e9)
    print(f"SPEED: reads {reads:.0f} and writes {writes:.0f} tokens a second; a first question is about {3000 / reads + 60 / writes:.0f} seconds")
    if not reachable(ADDRESS):
        raise SystemExit("The model runs, but this network does not let the tunnel through, so the address cannot be used.")
    print("ADDRESS:", ADDRESS)
    print("KEY:", "the one given in HIS_LOCAL_KEY" if os.environ.get("HIS_LOCAL_KEY") else KEY)


if __name__ == "__main__":  # also true under exec() in a notebook cell
    main()
