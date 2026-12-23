"""A photo from a phone is made safe and small before it is sent anywhere: rotated upright, shrunk, stripped of its
location data. A PDF is only checked. Synthetic pictures only."""

import io
import re

import pytest
from PIL import Image, ImageDraw, ImageFilter

from app.agents import invoice_image as img


def jpeg(size: tuple[int, int], orientation: int = 1, color: str = "white", exif_gps: bool = False) -> bytes:
    picture = Image.new("RGB", size, color)
    exif = Image.Exif()
    exif[0x0112] = orientation
    if exif_gps:
        exif[0x010F] = "SecretPhoneMaker"  # any tag stands in for the location data
    buffer = io.BytesIO()
    picture.save(buffer, "JPEG", exif=exif, quality=95)
    return buffer.getvalue()


def decode(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


def test_a_large_phone_photo_is_shrunk_to_what_the_reader_can_use() -> None:
    data, media = img.prepare(jpeg((4000, 3000)), "image/jpeg")
    picture = decode(data)
    assert media == "image/jpeg" and max(picture.size) == img.MAX_EDGE and len(data) < 5_000_000


def test_a_small_photo_is_not_enlarged() -> None:
    data, _ = img.prepare(jpeg((800, 600)), "image/jpeg")
    assert decode(data).size == (800, 600)


def test_a_sideways_photo_is_turned_upright_using_the_phones_note() -> None:
    data, _ = img.prepare(jpeg((1200, 800), orientation=6), "image/jpeg")  # 6: rotate 90 to view
    assert decode(data).size == (800, 1200)


def test_location_and_phone_details_are_removed() -> None:
    data, _ = img.prepare(jpeg((1000, 700), exif_gps=True), "image/jpeg")
    assert b"SecretPhoneMaker" not in data and not decode(data).getexif()


def test_a_png_with_a_see_through_background_becomes_a_white_page() -> None:
    buffer = io.BytesIO()
    Image.new("RGBA", (300, 200), (0, 0, 0, 0)).save(buffer, "PNG")
    data, media = img.prepare(buffer.getvalue(), "image/png")
    assert media == "image/jpeg" and decode(data).convert("RGB").getpixel((5, 5)) == (255, 255, 255)


@pytest.mark.parametrize("media", ["image/jpeg", "image/png", "image/webp"])
def test_a_broken_or_fake_image_is_refused(media: str) -> None:
    with pytest.raises(img.BadInvoiceFile):
        img.prepare(b"\xff\xd8\xff\xe0 this is not really a picture", media)


def test_a_picture_made_to_exhaust_memory_is_refused_before_it_is_opened_fully() -> None:
    buffer = io.BytesIO()
    Image.new("1", (20_000, 20_000)).save(buffer, "PNG")  # 400 million pixels, tiny file
    with pytest.raises(img.BadInvoiceFile):
        img.prepare(buffer.getvalue(), "image/png")


def pdf(pages: int) -> bytes:
    body = b"%PDF-1.4\n" + b"".join(b"%d 0 obj\n<< /Type /Page /Parent 1 0 R >>\nendobj\n" % n for n in range(3, 3 + pages))
    return body + b"2 0 obj\n<< /Type /Pages /Count %d >>\nendobj\n%%%%EOF" % pages


def test_a_pdf_is_passed_on_as_it_is_when_short_enough() -> None:
    data = pdf(3)
    assert img.prepare(data, "application/pdf") == (data, "application/pdf")
    assert img.page_count(data) == 3


def test_a_pdf_with_too_many_pages_is_refused() -> None:
    assert re.search(rb"/Type /Pages", pdf(img.MAX_PAGES + 1))  # the Pages node must not be counted as a page
    with pytest.raises(img.BadInvoiceFile):
        img.prepare(pdf(img.MAX_PAGES + 1), "application/pdf")


def page(size: tuple[int, int] = (1600, 1100)) -> Image.Image:
    """A white sheet covered in lines of small black text, like a bill."""
    picture = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(picture)
    for row in range(40):
        draw.text((30, 20 + row * 24), f"ACILOC 150MG TAB  AC26{row:02d}  06/28  45.00  32.00  5.00  638.40", fill="black")
    return picture


def encoded(picture: Image.Image) -> bytes:
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=92)
    return out.getvalue()


def test_a_sharp_readable_photo_has_no_quality_warning() -> None:
    assert img.quality(encoded(page())) == ""


def test_a_blurred_photo_is_called_blurry() -> None:
    assert img.quality(encoded(page().filter(ImageFilter.GaussianBlur(2.5)))) == "blurry"


def test_a_tiny_photo_is_called_small() -> None:
    assert img.quality(encoded(page((640, 440)))) == "small"


def test_a_pdf_has_no_photo_quality_to_judge() -> None:
    assert img.quality(pdf(1)) == ""
