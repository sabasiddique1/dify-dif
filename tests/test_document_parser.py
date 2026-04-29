import sys
import types
from types import SimpleNamespace

fake_pymupdf = types.ModuleType("pymupdf")
fake_pymupdf.Page = object
sys.modules.setdefault("pymupdf", fake_pymupdf)

fake_ocr_module = types.ModuleType("app.ocr")


def _fake_ocr_result(*args, **kwargs):
    return None


fake_ocr_module.ocr_image_region = _fake_ocr_result
fake_ocr_module.ocr_page = _fake_ocr_result
sys.modules.setdefault("app.ocr", fake_ocr_module)

from app.config import ParserSettings
from app.document_parser import _prepare_ocr_text, _should_run_image_ocr, _should_run_page_ocr


def test_should_run_page_ocr_for_empty_text_image_page():
    page = SimpleNamespace(rect=SimpleNamespace(width=600.0, height=800.0))
    settings = ParserSettings(ocr_enabled=True)

    should_run, trigger = _should_run_page_ocr(
        page_text="",
        text_blocks=[],
        images=[{"area_ratio": 0.9}],
        page=page,
        settings=settings,
    )

    assert should_run is True
    assert trigger == "empty_text_extraction"


def test_should_run_image_ocr_for_figure_caption():
    settings = ParserSettings(ocr_enabled=True, image_ocr_enabled=True)
    should_run, trigger = _should_run_image_ocr(
        image={
            "area_ratio": 0.2,
            "caption_text": "Fig. 3. Corrosion chart",
            "context_before": "",
            "context_after": "",
        },
        page_text="This page includes a figure.",
        settings=settings,
    )

    assert should_run is True
    assert trigger == "caption_or_context_suggests_textual_image"


def test_prepare_ocr_text_keeps_novel_chart_value():
    extracted_text = "eastern mediterranean 2.5 kilograms CO2e/boe 1st ~70% woman electricity"
    ocr_text = (
        "eastern mediterranean\n"
        "2.5 kilograms CO2e/boe\n"
        "47%\n"
        "very good\n"
        "~70%\n"
    )

    prepared = _prepare_ocr_text(ocr_text, reference_text=extracted_text, min_chars=8)

    assert "47%" in prepared
    assert "very good" in prepared
