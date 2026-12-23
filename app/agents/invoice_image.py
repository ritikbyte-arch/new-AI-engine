"""Makes an uploaded invoice safe and small before it goes to the reader.

A phone photo is often over the model's 5 MB image limit, lies sideways (the phone only notes the turn in a tag),
and carries the phone's details and location. This turns it upright, shrinks it, re-encodes it (which drops those
tags) and refuses anything that is not a real picture. A PDF is only checked for its page count.
"""

import io
import re

from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

MAX_EDGE = 1568  # longest side the reader uses anyway: more pixels only cost more
MAX_PIXELS = 60_000_000  # a phone camera is about 12 to 50 million; more is a decompression bomb
MAX_PAGES = 10
JPEG_QUALITY = 90
MIN_EDGE = 900  # a shorter photo loses the small print
MIN_SHARPNESS = 1.5  # % of strong edge pixels: readable bills measured 3 to 17, blurred copies 0.1 to 0.9

Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class BadInvoiceFile(ValueError):
    """The file cannot be read as an invoice picture or PDF."""


def page_count(pdf: bytes) -> int:
    """Pages in a PDF, counted from its page objects (the /Pages tree node is not a page)."""
    return len(re.findall(rb"/Type\s*/Page(?![A-Za-z])", pdf))


def quality(data: bytes) -> str:
    """"blurry" or "small" when the photo is likely to be misread, else "". The reader sometimes gives a wrong digit
    instead of an empty value on such a photo, so the user is told to check every number against the bill."""
    try:
        with Image.open(io.BytesIO(data)) as opened:
            if max(opened.size) < MIN_EDGE:
                return "small"
            grey = ImageOps.exif_transpose(opened).convert("L")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        return ""
    grey.thumbnail((MAX_EDGE, MAX_EDGE))
    histogram = grey.filter(ImageFilter.FIND_EDGES).histogram()
    strong = 100 * sum(histogram[40:]) / max(sum(histogram), 1)
    return "blurry" if strong < MIN_SHARPNESS else ""


def prepare(data: bytes, media: str) -> tuple[bytes, str]:
    if media == "application/pdf":
        if page_count(data) > MAX_PAGES:
            raise BadInvoiceFile(f"more than {MAX_PAGES} pages")
        return data, media
    try:
        with Image.open(io.BytesIO(data)) as opened:
            if opened.width * opened.height > MAX_PIXELS:
                raise BadInvoiceFile("picture too large")
            upright = ImageOps.exif_transpose(opened)
            flat = Image.new("RGB", upright.size, "white")
            rgba = upright.convert("RGBA")
            flat.paste(rgba, mask=rgba.getchannel("A"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise BadInvoiceFile("not a readable picture") from error
    flat.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)  # only ever smaller
    out = io.BytesIO()
    flat.save(out, "JPEG", quality=JPEG_QUALITY)  # no EXIF is written
    return out.getvalue(), "image/jpeg"
