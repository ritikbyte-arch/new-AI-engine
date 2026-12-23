"""Serves the fine-tuned model from a Modal GPU so AI Admin can use it. For testing with test data only.

From his-ai, with HIS_LOCAL_KEY set to a long random key:
    modal deploy training/modal_serve.py
then run `uv run python scripts/colab_bridge.py <the printed address>` and give AI Admin the same key.
The GPU is billed only while it runs; it stops 5 minutes after the last question.
Questions travel to Modal, so never use it with real patient data.
"""

import json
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
OCR_MODEL = "PaddlePaddle/PaddleOCR-VL-1.5"  # reads bill pictures on the same GPU; Apache 2.0
OCR_HOME = "/model/hf"
MAX_PICTURE = 12 * 1024 * 1024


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


def bake_ocr() -> None:
    """Puts the OCR weights into the image too, so the first picture does not wait for a download."""
    from huggingface_hub import snapshot_download

    snapshot_download(OCR_MODEL)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "zstd")
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
    .pip_install("gdown")
    .add_local_file(SERVE if SERVE.exists() else "/root/colab_serve.py", "/root/colab_serve.py", copy=True)
    .run_function(bake, args=(TRAINED_RUN,), volumes={"/trained": modal.Volume.from_name("his-finetune", create_if_missing=True)})
    .pip_install("torch", "torchvision", "transformers>=5.0.0", "accelerate", "pillow", "huggingface_hub")
    .env({"HF_HOME": OCR_HOME})
    .run_function(bake_ocr)
)
app = modal.App(os.environ.get("HIS_APP_NAME", "his-llama"))  # another name deploys a second model next to the live one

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

    colab_serve.EXTRA_ROUTES["/ocr"] = read_picture
    colab_serve.start_ollama()
    server = ThreadingHTTPServer(("0.0.0.0", 8000), colab_serve.Gate)  # every request needs the key
    threading.Thread(target=server.serve_forever, daemon=True).start()


_ocr: dict[str, object] = {}
_ocr_lock = threading.Lock()


def read_picture(body: bytes) -> tuple[int, str, bytes]:
    """POST /ocr with the picture bytes -> {"text": ...}. One picture at a time on the GPU. Nothing is stored or logged."""
    import io

    if not body or len(body) > MAX_PICTURE:
        return 413 if body else 400, "application/json", b'{"error":"send one picture, 12 MB at most"}'
    with _ocr_lock:
        if not _ocr:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            _ocr["torch"] = torch
            _ocr["processor"] = AutoProcessor.from_pretrained(OCR_MODEL)
            # a T4 has no bfloat16: half precision is what it computes in fastest
            _ocr["model"] = AutoModelForImageTextToText.from_pretrained(OCR_MODEL, torch_dtype=torch.float16).to("cuda").eval()
        from PIL import Image

        torch, processor, model = _ocr["torch"], _ocr["processor"], _ocr["model"]
        picture = Image.open(io.BytesIO(body)).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": picture}, {"type": "text", "text": "OCR:"}]}]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            images_kwargs={"size": {"shortest_edge": 112896, "longest_edge": 1280 * 28 * 28}},
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=3072, do_sample=False)
        text = processor.decode(out[0][inputs["input_ids"].shape[-1]:-1])
    return 200, "application/json", json.dumps({"text": text}, ensure_ascii=False).encode()
