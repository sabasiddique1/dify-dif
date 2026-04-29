from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import shutil

import pymupdf as fitz

from app.cleaner import clean_text
from app.config import ParserSettings

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional dependency
    Image = None

try:
    import pytesseract
except ImportError:  # pragma: no cover - optional dependency
    pytesseract = None


@dataclass(frozen=True)
class OCRResult:
    text: str
    engine: str
    mode: str
    available: bool


def is_ocr_backend_available(settings: ParserSettings, backend: str) -> bool:
    backend = backend.lower()

    if backend == "pymupdf":
        return bool(settings.ocr_tessdata_dir or shutil.which("tesseract"))

    if backend == "pytesseract":
        return (
            pytesseract is not None
            and Image is not None
            and shutil.which("tesseract") is not None
        )

    return False


def detect_ocr_backend(settings: ParserSettings) -> str:
    mode = settings.ocr_mode.lower()

    if mode == "pymupdf":
        return "pymupdf"
    if mode == "pytesseract":
        return "pytesseract"

    if is_ocr_backend_available(settings, "pymupdf"):
        return "pymupdf"
    if is_ocr_backend_available(settings, "pytesseract"):
        return "pytesseract"
    return ""


def _clean_ocr_text(text: str) -> str:
    return clean_text(text).strip()


def _pixmap_to_pil(pixmap: fitz.Pixmap) -> Image.Image:
    if Image is None:
        raise RuntimeError("Pillow is not installed")
    return Image.open(BytesIO(pixmap.tobytes("png")))


def _run_pymupdf_page_ocr(page: fitz.Page, settings: ParserSettings) -> str:
    kwargs = {
        "dpi": settings.ocr_dpi,
        "language": settings.ocr_languages,
        "full": False,
    }
    if settings.ocr_tessdata_dir:
        kwargs["tessdata"] = settings.ocr_tessdata_dir

    textpage = page.get_textpage_ocr(**kwargs)
    return _clean_ocr_text(page.get_text(textpage=textpage))


def _run_pytesseract_on_pixmap(pixmap: fitz.Pixmap, settings: ParserSettings) -> str:
    if pytesseract is None:
        return ""

    image = _pixmap_to_pil(pixmap).convert("L")
    text = pytesseract.image_to_string(
        image,
        lang=settings.ocr_languages,
        config="--psm 6",
    )
    return _clean_ocr_text(text)


def ocr_page(page: fitz.Page, settings: ParserSettings) -> OCRResult:
    if not settings.ocr_enabled:
        return OCRResult(text="", engine="", mode=settings.ocr_mode, available=False)

    backend = detect_ocr_backend(settings)
    if not backend:
        return OCRResult(text="", engine="", mode=settings.ocr_mode, available=False)

    try:
        if backend == "pymupdf":
            text = _run_pymupdf_page_ocr(page, settings)
        else:
            matrix = fitz.Matrix(settings.ocr_dpi / 72.0, settings.ocr_dpi / 72.0)
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            text = _run_pytesseract_on_pixmap(pixmap, settings)
    except Exception:
        return OCRResult(text="", engine=backend, mode=settings.ocr_mode, available=False)

    return OCRResult(text=text, engine=backend, mode=settings.ocr_mode, available=True)


def ocr_image_region(
    page: fitz.Page,
    bbox: tuple[float, float, float, float],
    settings: ParserSettings,
) -> OCRResult:
    if not settings.ocr_enabled or not settings.image_ocr_enabled:
        return OCRResult(text="", engine="", mode=settings.ocr_mode, available=False)

    backend = detect_ocr_backend(settings)
    if not backend:
        return OCRResult(text="", engine="", mode=settings.ocr_mode, available=False)

    try:
        rect = fitz.Rect(bbox)
        matrix = fitz.Matrix(settings.ocr_dpi / 72.0, settings.ocr_dpi / 72.0)
        pixmap = page.get_pixmap(matrix=matrix, clip=rect, alpha=False)

        if backend == "pymupdf" and is_ocr_backend_available(settings, "pytesseract"):
            text = _run_pytesseract_on_pixmap(pixmap, settings)
            engine = "pytesseract"
        elif backend == "pytesseract":
            text = _run_pytesseract_on_pixmap(pixmap, settings)
            engine = "pytesseract"
        else:
            text = ""
            engine = backend
    except Exception:
        return OCRResult(text="", engine=backend, mode=settings.ocr_mode, available=False)

    return OCRResult(text=text, engine=engine, mode=settings.ocr_mode, available=True)
