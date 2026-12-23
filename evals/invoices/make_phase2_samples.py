"""Hard-photo copies of the synthetic invoice, for live upload tests: sideways, blurry, tiny. Synthetic only.

Run: uv run --no-sync python evals/invoices/make_phase2_samples.py
"""

import io
from pathlib import Path

from PIL import Image, ImageFilter

HERE = Path(__file__).parent / "samples"
source = Image.open(HERE / "synthetic_sharma.png").convert("RGB")


def save(name: str, picture: Image.Image, quality: int = 90) -> None:
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=quality)
    (HERE / name).write_bytes(out.getvalue())
    print(name, len(out.getvalue()) // 1024, "KB", picture.size)


save("synthetic_sideways.jpg", source.rotate(90, expand=True))  # a phone held sideways, with no turn note
save("synthetic_blurry.jpg", source.filter(ImageFilter.GaussianBlur(2.2)))
save("synthetic_big.jpg", source.resize((source.width * 4, source.height * 4), Image.Resampling.BICUBIC), 97)
