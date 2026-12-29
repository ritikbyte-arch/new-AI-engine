"""Adds the /ocr route (PaddleOCR-VL-1.5 reads a bill picture) to a model server started by colab_serve.py. Test bills only.

Colab, after the cell that ran colab_serve.py and printed ADDRESS and KEY:
    !pip install -q "transformers>=5.0.0" accelerate pillow
    exec(open("/content/colab_ocr.py").read())
The picture goes to this Colab GPU and nowhere else; the route sits behind the same key as the model.

Same reading as modal_serve.read_picture (a deployed Modal app that this file must not disturb), so Colab and Modal
give the same text for the same picture.
"""

import io
import json
import os
import threading

OCR_MODEL = os.environ.get("HIS_OCR_MODEL") or "PaddlePaddle/PaddleOCR-VL-1.5"  # Apache 2.0
MAX_PICTURE = 12 * 1024 * 1024
_ocr: dict[str, object] = {}
_ocr_lock = threading.Lock()


def _load() -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    _ocr["torch"] = torch
    _ocr["processor"] = AutoProcessor.from_pretrained(OCR_MODEL)
    # a T4 has no bfloat16: half precision is what it computes in fastest. Without a GPU (a PC running scripts/local_ocr.py)
    # float32 is the safe choice on a CPU.
    device, dtype = ("cuda", torch.float16) if torch.cuda.is_available() else ("cpu", torch.float32)
    _ocr["model"] = AutoModelForImageTextToText.from_pretrained(OCR_MODEL, torch_dtype=dtype).to(device).eval()


def read_picture(body: bytes, task: str = "OCR:") -> tuple[int, str, bytes]:
    """POST /ocr with the picture bytes -> {"text": ...}. One picture at a time on the GPU. Nothing is stored or logged."""
    from PIL import Image

    if not body or len(body) > MAX_PICTURE:
        return 413 if body else 400, "application/json", b'{"error":"send one picture, 12 MB at most"}'
    with _ocr_lock:
        if not _ocr:
            _load()
        torch, processor, model = _ocr["torch"], _ocr["processor"], _ocr["model"]
        picture = Image.open(io.BytesIO(body)).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": picture}, {"type": "text", "text": task}]}]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            images_kwargs={"size": {"shortest_edge": 112896, "longest_edge": 1280 * 28 * 28}},
        ).to(model.device)
        # use_cache is explicit: without it this model re-reads the whole picture for every token (about 1 token/s on a T4, 25x slower)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=3072, do_sample=False, use_cache=True)
        text = processor.decode(out[0][inputs["input_ids"].shape[-1]:-1])
    return 200, "application/json", json.dumps({"text": text}, ensure_ascii=False).encode()


try:
    EXTRA_ROUTES["/ocr"] = read_picture  # type: ignore[name-defined]  # EXTRA_ROUTES comes from colab_serve.py's cell
except NameError:
    raise SystemExit("Run the colab_serve.py cell first; this file adds /ocr to it.") from None
with _ocr_lock:
    _load()  # load now, so the first picture is not slow and a problem shows in this cell
print("OCR ready: POST /ocr")
