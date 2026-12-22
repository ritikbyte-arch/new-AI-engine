"""Runs training/finetune.py on a Modal A100 GPU. Made-up data only.

    modal volume create his-finetune
    modal volume put his-finetune .data/training/dataset-v3/train.jsonl /data/train.jsonl
    modal run training/modal_train.py --run trial --max-steps 30     (a short check of the whole path)
    modal run --detach training/modal_train.py --run v3              (the full run)

Writes /<run>/his-llama.gguf, the adapter and result.json to the volume.
The GPU is billed while it runs; a stopped full run continues from its last checkpoint.
"""

from pathlib import Path
from typing import Any

import modal

VOLUME = Path("/vol")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "cmake", "build-essential")
    .pip_install("unsloth", "datasets", "gguf", "sentencepiece")
    .run_commands(
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp /llama.cpp",
        "cmake -S /llama.cpp -B /llama.cpp/build -DLLAMA_CURL=OFF",
        "cmake --build /llama.cpp/build --target llama-quantize -j 8",
    )
    .add_local_file(Path(__file__).with_name("finetune.py"), "/root/finetune.py")
)
app = modal.App("his-finetune")
volume = modal.Volume.from_name("his-finetune", create_if_missing=True)


@app.function(image=image, gpu="A100", volumes={str(VOLUME): volume}, timeout=6 * 3600, max_containers=1)
def train(run: str, epochs: int, max_steps: int) -> dict[str, Any]:
    from finetune import fine_tune

    return fine_tune(VOLUME / "data" / "train.jsonl", VOLUME / run, Path("/llama.cpp"), Path("/tmp"), epochs,
                     max_steps, volume.commit, batch=2)


@app.local_entrypoint()
def main(run: str = "v2", epochs: int = 2, max_steps: int = 0) -> None:
    print(train.remote(run, epochs, max_steps))
