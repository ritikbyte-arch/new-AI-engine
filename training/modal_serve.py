"""Serves the fine-tuned model from a Modal GPU so AI Admin can use it. For testing with test data only.

From his-ai, with HIS_LOCAL_KEY set to a long random key:
    modal deploy training/modal_serve.py
then run `uv run python scripts/colab_bridge.py <the printed address>` and give AI Admin the same key.
The GPU is billed only while it runs; it stops 5 minutes after the last question.
Questions travel to Modal, so never use it with real patient data.
"""

import os
import subprocess
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import modal

DRIVE_ID = "1sHNJ2zJ1HcUvMu0TaFxR-St6rx47CY9g"  # the first fine-tuned GGUF, shared by link
# a run name from training/modal_train.py to serve that model instead; "" serves the first one (the way back)
TRAINED_RUN = os.environ.get("HIS_MODEL_RUN", "v2")
SERVE = Path(__file__).with_name("colab_serve.py")


def bake(run: str) -> None:
    """Puts the model into the image, so a cold start does not fetch it again. A new run name rebuilds it."""
    import shutil

    import colab_serve

    Path("/model").mkdir(exist_ok=True)
    if run:
        shutil.copy(f"/trained/{run}/his-llama.gguf", "/model/his-llama.gguf")
    else:
        subprocess.run(["gdown", DRIVE_ID, "-O", "/model/his-llama.gguf"], check=True)
    colab_serve.start_ollama()
    colab_serve.make_model()


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "zstd")
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
    .pip_install("gdown")
    .add_local_file(SERVE if SERVE.exists() else "/root/colab_serve.py", "/root/colab_serve.py", copy=True)
    .run_function(bake, args=(TRAINED_RUN,), volumes={"/trained": modal.Volume.from_name("his-finetune", create_if_missing=True)})
)
app = modal.App("his-llama")

if modal.is_local() and len(os.environ.get("HIS_LOCAL_KEY", "")) < 24:
    raise SystemExit("Set HIS_LOCAL_KEY to a random key of at least 24 characters first.")


@app.function(
    image=image,
    gpu="T4",
    secrets=[modal.Secret.from_dict({"HIS_LOCAL_KEY": os.environ.get("HIS_LOCAL_KEY", "")})],
    scaledown_window=300,
    max_containers=1,  # one GPU at most, whatever is asked of it
    timeout=600,
)
@modal.concurrent(max_inputs=4)
@modal.web_server(8000, startup_timeout=300)
def serve() -> None:
    import colab_serve

    colab_serve.start_ollama()
    server = ThreadingHTTPServer(("0.0.0.0", 8000), colab_serve.Gate)  # every request needs the key
    threading.Thread(target=server.serve_forever, daemon=True).start()
