"""Reads bill pictures with PaddleOCR-VL-1.5 on a Modal GPU. SYNTHETIC bills only (training/invoice_synth.py).

    modal run training/modal_ocr.py --split test --limit 6 --task ocr --out .data/tmp/ocr-trial.json
    modal run training/modal_ocr.py --split train --limit 600 --task ocr --out .data/training/invoice-vision/ocr-train.json

Why: the owner wants PaddleOCR-VL-1.5 beside the local Llama model, on Modal. The project rule is that nothing real
goes to a remote GPU, so only the made-up bills are ever sent. A real supplier bill stays on the hospital's computer.
The output file is {image: text}; `evals.invoices.ocr_score` scores it against the exact answers, and
`training.invoice_text_rows` turns it into text-to-Invoice training rows for the Llama model.
The GPU is billed only while it runs (stops 2 minutes after the last call).
"""

import json
from pathlib import Path

import modal

MODEL = "PaddlePaddle/PaddleOCR-VL-1.5"
PROMPTS = {"ocr": "OCR:", "table": "Table Recognition:"}  # "page" is the official pipeline, not a prompt
CACHE = "/cache"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "torchvision", "transformers>=5.0.0", "accelerate", "pillow", "huggingface_hub")
    .env({"HF_HOME": f"{CACHE}/hf"})
)
# the official page-level pipeline (layout detection + the 0.9B model per region): tables keep their rows
page_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.2-cudnn-runtime-ubuntu22.04", add_python="3.12")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("paddlepaddle-gpu==3.2.1", index_url="https://www.paddlepaddle.org.cn/packages/stable/cu126/",
                 extra_index_url="https://pypi.org/simple")
    .pip_install("paddleocr[doc-parser]>=3.4.0", "pillow")
    .env({"PADDLE_PDX_CACHE_HOME": f"{CACHE}/paddlex", "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True"})
)
app = modal.App("his-ocr")
cache = modal.Volume.from_name("his-ocr-cache", create_if_missing=True)


@app.cls(image=image, gpu=["L4", "A10G", "L40S", "A100"], volumes={CACHE: cache}, scaledown_window=120, timeout=600, max_containers=3)
class Reader:
    @modal.enter()
    def load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(MODEL)
        ip = self.processor.image_processor  # the attribute name differs between transformers versions
        size = getattr(ip, "size", None) or {}
        self.min_pixels = getattr(ip, "min_pixels", None) or (size.get("shortest_edge") if isinstance(size, dict) else None) or 112896
        self.model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda").eval()
        cache.commit()  # the weights are kept for the next start

    @modal.method()
    def read(self, pictures: dict[str, bytes], task: str = "ocr", max_new_tokens: int = 3072) -> dict[str, str]:
        import io

        from PIL import Image

        max_pixels = 1280 * 28 * 28
        texts: dict[str, str] = {}
        for name, data in pictures.items():  # one picture at a time: a bill photo is one element for this model
            picture = Image.open(io.BytesIO(data)).convert("RGB")
            messages = [{"role": "user", "content": [{"type": "image", "image": picture}, {"type": "text", "text": PROMPTS[task]}]}]
            inputs = self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                images_kwargs={"size": {"shortest_edge": self.min_pixels, "longest_edge": max_pixels}},
            ).to(self.model.device)
            with self.torch.no_grad():
                out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            texts[name] = self.processor.decode(out[0][inputs["input_ids"].shape[-1]:-1])
        return texts


@app.cls(image=page_image, gpu=["L4", "A10G", "L40S", "A100"], volumes={CACHE: cache}, scaledown_window=120, timeout=240, max_containers=3)  # a call that hangs is killed after 4 minutes
class PageReader:
    @modal.enter()
    def load(self) -> None:
        from paddleocr import PaddleOCRVL

        self.pipeline = PaddleOCRVL(pipeline_version="v1.5")
        cache.commit()

    @modal.method()
    def read(self, pictures: dict[str, bytes], task: str = "page", max_new_tokens: int = 0) -> dict[str, str]:
        import tempfile
        import time
        from pathlib import Path as P

        texts: dict[str, str] = {}
        for name, data in pictures.items():
            began = time.time()
            with tempfile.TemporaryDirectory() as folder:
                path = P(folder) / "bill.jpg"
                path.write_bytes(data)
                parts = []
                for result in self.pipeline.predict(str(path)):
                    markdown = result.markdown
                    parts.append(markdown.get("markdown_texts", "") if isinstance(markdown, dict) else str(markdown))
                texts[name] = "\n".join(parts)
            print(f"page read in {time.time() - began:.1f}s, {len(texts[name])} characters", flush=True)
        return texts


@app.local_entrypoint()
def main(split: str = "test", limit: int = 6, task: str = "ocr", out: str = ".data/tmp/ocr-trial.json", start: int = 0,
         batch: int = 8, src: str = ".data/training/invoice-vision") -> None:
    root = Path(src)
    rows = [json.loads(line) for line in (root / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if line][start:start + limit]
    result: dict[str, str] = {}
    chunks = [rows[i:i + batch] for i in range(0, len(rows), batch)]
    reader = PageReader() if task == "page" else Reader()
    outputs = reader.read.map([{r["image"]: (root / r["image"]).read_bytes() for r in c} for c in chunks], kwargs={"task": task},
                              return_exceptions=True, order_outputs=False)
    done = 0
    for texts in outputs:
        done += 1
        if isinstance(texts, BaseException):  # a hung or failed call: those bills are simply left out
            print(f"chunk failed: {type(texts).__name__}", flush=True)
            continue
        for image, text in texts.items():
            result[image] = text
        print(f"{done}/{len(chunks)} chunks, {len(result)} bills", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print("wrote", out, len(result))
