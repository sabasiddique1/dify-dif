from __future__ import annotations

from pathlib import Path
import re

import pymupdf as fitz

from app.cleaner import clean_text
from app.config import ParserSettings, get_parser_settings
from app.ocr import ocr_image_region, ocr_page


CAPTION_PREFIX_RE = re.compile(r"^(figure|fig\.|table|chart|image)\b", re.IGNORECASE)
IMAGE_CAPTION_PREFIX_RE = re.compile(r"^(figure|fig\.|chart|image)\b", re.IGNORECASE)
TABLE_CAPTION_PREFIX_RE = re.compile(r"^table\b", re.IGNORECASE)
SECTION_PREFIX_RE = re.compile(r"^(section|part|chapter|appendix)\b", re.IGNORECASE)
NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+)*[\.\)]?\s+[A-Z]")


def _bbox_to_tuple(bbox) -> tuple[float, float, float, float]:
    return tuple(float(value) for value in bbox)


def _bbox_area(bbox: tuple[float, float, float, float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _horizontal_overlap_ratio(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    overlap = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    width = min(max(1.0, left[2] - left[0]), max(1.0, right[2] - right[0]))
    return overlap / width


def _bbox_overlap_ratio(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    overlap_width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    overlap_height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    overlap_area = overlap_width * overlap_height
    smallest_area = min(max(1.0, _bbox_area(left)), max(1.0, _bbox_area(right)))
    return overlap_area / smallest_area


def _vertical_gap(
    block_bbox: tuple[float, float, float, float],
    target_bbox: tuple[float, float, float, float],
) -> float:
    if block_bbox[3] <= target_bbox[1]:
        return target_bbox[1] - block_bbox[3]
    if block_bbox[1] >= target_bbox[3]:
        return block_bbox[1] - target_bbox[3]
    return 0.0


def _element_sort_key(element: dict) -> tuple[float, float, float]:
    bbox = element["bbox"]
    return (
        element.get("sort_weight", 0),
        round(bbox[1], 2),
        round(bbox[0], 2),
    )


def _word_count(text: str) -> int:
    return len(text.split())


def _token_overlap_ratio(left: str, right: str) -> float:
    left_tokens = {token for token in re.findall(r"\w+", left.lower()) if len(token) > 2}
    right_tokens = {token for token in re.findall(r"\w+", right.lower()) if len(token) > 2}

    if not left_tokens or not right_tokens:
        return 0.0

    return len(left_tokens & right_tokens) / min(len(left_tokens), len(right_tokens))


def _normalize_text_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%./-]+", " ", text.lower())).strip()


def _contains_visual_text_signal(text: str) -> bool:
    lowered = text.lower()
    return (
        any(char.isdigit() for char in text)
        or "%" in text
        or any(keyword in lowered for keyword in ("figure", "fig.", "chart", "graph", "diagram", "axis", "legend"))
    )


def _extract_block_text(block: dict) -> tuple[str, float]:
    lines = []
    max_font_size = 0.0

    for line in block.get("lines", []):
        spans = line.get("spans", [])
        span_text = "".join(span.get("text", "") for span in spans).strip()
        if span_text:
            lines.append(span_text)
        for span in spans:
            max_font_size = max(max_font_size, float(span.get("size", 0.0)))

    return clean_text("\n".join(lines)), max_font_size


def _looks_like_heading(text: str, max_font_size: float) -> bool:
    words = text.split()
    word_count = len(words)

    if not text or word_count == 0 or word_count > 16:
        return False

    if text.upper().startswith("TABLE OF CONTENTS"):
        return True

    if CAPTION_PREFIX_RE.match(text):
        return False

    if text.endswith("?"):
        return False

    if SECTION_PREFIX_RE.match(text):
        return True

    if NUMBERED_HEADING_RE.match(text) and word_count <= 10:
        return True

    alpha_text = re.sub(r"[^A-Za-z ]", "", text).strip()
    if alpha_text and alpha_text == alpha_text.upper() and word_count <= 10:
        return True

    if max_font_size >= 14.0 and word_count <= 12:
        return True

    return False


def _caption_prefix_matches(element_type: str, text: str) -> bool:
    if element_type == "table":
        return bool(TABLE_CAPTION_PREFIX_RE.match(text))
    return bool(IMAGE_CAPTION_PREFIX_RE.match(text))


def _extract_text_blocks(page: fitz.Page, page_number: int) -> list[dict]:
    data = page.get_text("dict", sort=True)
    text_blocks = []

    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue

        text, max_font_size = _extract_block_text(block)
        if not text:
            continue

        bbox = _bbox_to_tuple(block["bbox"])
        text_blocks.append({
            "element_id": f"page_{page_number}_text_{block['number']}",
            "type": "text",
            "text": text,
            "bbox": bbox,
            "page_number": page_number,
            "max_font_size": round(max_font_size, 2),
            "role": "heading" if _looks_like_heading(text, max_font_size) else "paragraph",
        })

    return text_blocks


def _sort_by_yx(elements: list[dict]) -> list[dict]:
    return sorted(elements, key=lambda element: (round(element["bbox"][1], 2), round(element["bbox"][0], 2)))


def _order_column_section(elements: list[dict], page_width: float) -> list[dict]:
    sorted_elements = _sort_by_yx(elements)
    if len(sorted_elements) < 4:
        return sorted_elements

    page_mid = page_width / 2.0
    narrow_threshold = page_width * 0.55
    left = []
    right = []
    middle = []

    for element in sorted_elements:
        bbox = element["bbox"]
        width = bbox[2] - bbox[0]
        center_x = (bbox[0] + bbox[2]) / 2.0

        if width <= narrow_threshold and center_x < page_mid * 0.95:
            left.append(element)
        elif width <= narrow_threshold and center_x > page_mid * 1.05:
            right.append(element)
        else:
            middle.append(element)

    if len(left) < 2 or len(right) < 2:
        return sorted_elements

    ordered = []
    if middle:
        ordered.extend(_sort_by_yx(middle))
    ordered.extend(_sort_by_yx(left))
    ordered.extend(_sort_by_yx(right))
    return ordered


def _order_page_elements(elements: list[dict], page_width: float) -> list[dict]:
    sorted_elements = _sort_by_yx(elements)
    if len(sorted_elements) < 4:
        return sorted_elements

    full_width_threshold = page_width * 0.65
    ordered = []
    current_section = []

    for element in sorted_elements:
        bbox = element["bbox"]
        width = bbox[2] - bbox[0]

        if width >= full_width_threshold:
            ordered.extend(_order_column_section(current_section, page_width))
            ordered.append(element)
            current_section = []
        else:
            current_section.append(element)

    ordered.extend(_order_column_section(current_section, page_width))
    return ordered


def _find_nearby_text_blocks(
    target_bbox: tuple[float, float, float, float],
    text_blocks: list[dict],
    max_gap: float = 120.0,
    min_horizontal_overlap: float = 0.15,
) -> tuple[list[dict], list[dict]]:
    above = []
    below = []

    for block in text_blocks:
        bbox = block["bbox"]
        if _horizontal_overlap_ratio(bbox, target_bbox) < min_horizontal_overlap:
            continue

        gap = _vertical_gap(bbox, target_bbox)
        if gap > max_gap:
            continue

        if bbox[3] <= target_bbox[1]:
            above.append((gap, block))
        elif bbox[1] >= target_bbox[3]:
            below.append((gap, block))

    above.sort(key=lambda item: item[0])
    below.sort(key=lambda item: item[0])
    return [block for _, block in above], [block for _, block in below]


def _pick_caption_text(
    element_type: str,
    above_blocks: list[dict],
    below_blocks: list[dict],
) -> tuple[str, str | None]:
    candidates = []

    for direction, blocks in (("above", above_blocks), ("below", below_blocks)):
        for block in blocks[:3]:
            text = block["text"]
            word_count = len(text.split())

            if _caption_prefix_matches(element_type, text):
                return text, block["element_id"]

            if (
                element_type == "image"
                and word_count <= 4
                and text.upper() == text
                and not IMAGE_CAPTION_PREFIX_RE.match(text)
            ):
                continue

            if word_count <= 18:
                candidates.append((direction, word_count, text, block["element_id"]))

    if element_type == "table":
        for direction, _, text, block_id in candidates:
            if direction == "above":
                return text, block_id
    else:
        for direction, word_count, text, block_id in candidates:
            if direction == "below" and word_count <= 8:
                return text, block_id

    if element_type == "table" and candidates:
        _, _, text, block_id = candidates[0]
        return text, block_id

    return "", None


def _join_blocks_text(blocks: list[dict], exclude_id: str | None = None, limit: int = 2) -> str:
    parts = []

    for block in blocks:
        if exclude_id and block["element_id"] == exclude_id:
            continue
        parts.append(block["text"])
        if len(parts) >= limit:
            break

    return clean_text("\n".join(parts))


def _clean_cell(cell) -> str:
    if cell is None:
        return ""
    return clean_text(str(cell)).replace("\n", " ")


def _extract_novel_ocr_text(text: str, reference_text: str) -> str:
    normalized_reference = _normalize_text_for_match(reference_text)
    kept_lines = []
    seen = set()

    for raw_line in text.splitlines():
        line = clean_text(raw_line).strip()
        if not line:
            continue

        normalized_line = _normalize_text_for_match(line)
        if not normalized_line or normalized_line in seen:
            continue
        seen.add(normalized_line)

        overlap = _token_overlap_ratio(line, reference_text) if reference_text else 0.0
        contained = bool(normalized_reference and normalized_line in normalized_reference)
        if contained and not _contains_visual_text_signal(line):
            continue
        if overlap >= 0.9 and not _contains_visual_text_signal(line):
            continue

        kept_lines.append(line)

    return clean_text("\n".join(kept_lines)).strip()


def _prepare_ocr_text(text: str, reference_text: str, min_chars: int) -> str:
    candidate = clean_text(text).strip()
    if not candidate:
        return ""

    if not reference_text:
        if len(candidate) >= min_chars or _contains_visual_text_signal(candidate):
            return candidate
        return ""

    if _token_overlap_ratio(candidate, reference_text) < 0.85:
        if len(candidate) >= min_chars or _contains_visual_text_signal(candidate):
            return candidate
        return ""

    novel_text = _extract_novel_ocr_text(candidate, reference_text)
    if not novel_text:
        return ""

    if len(novel_text) >= min_chars or _contains_visual_text_signal(novel_text):
        return novel_text

    return ""


def _image_coverage_ratio(images: list[dict]) -> float:
    return min(1.0, sum(min(1.0, image.get("area_ratio", 0.0)) for image in images))


def _should_run_page_ocr(
    page_text: str,
    text_blocks: list[dict],
    images: list[dict],
    page: fitz.Page,
    settings: ParserSettings,
) -> tuple[bool, str]:
    if not settings.ocr_enabled:
        return False, ""

    page_area = max(1.0, page.rect.width * page.rect.height)
    image_coverage = _image_coverage_ratio(images)
    text_density = len(page_text) / page_area

    if not page_text.strip():
        return True, "empty_text_extraction"

    if not text_blocks and image_coverage >= settings.ocr_page_image_coverage_threshold:
        return True, "image_only_page"

    if (
        len(page_text) < settings.ocr_page_min_chars
        and image_coverage >= settings.ocr_page_image_coverage_threshold
    ):
        return True, "low_text_page_with_large_image_coverage"

    if (
        text_density < settings.ocr_page_density_threshold
        and image_coverage >= settings.ocr_page_image_coverage_threshold
    ):
        return True, "low_text_density"

    return False, ""


def _should_run_image_ocr(
    image: dict,
    page_text: str,
    settings: ParserSettings,
) -> tuple[bool, str]:
    if not settings.ocr_enabled or not settings.image_ocr_enabled:
        return False, ""

    if image.get("area_ratio", 0.0) < settings.ocr_image_area_threshold:
        return False, ""

    if (
        image.get("area_ratio", 0.0) >= settings.ocr_page_image_coverage_threshold
        and len(page_text) < settings.ocr_page_min_chars
    ):
        return False, ""

    signal = " ".join(
        filter(
            None,
            [
                image.get("caption_text", ""),
                image.get("context_before", ""),
                image.get("context_after", ""),
            ],
        )
    ).lower()

    if any(keyword in signal for keyword in ("figure", "fig.", "chart", "graph", "diagram")):
        return True, "caption_or_context_suggests_textual_image"

    if len(page_text) < settings.ocr_page_min_chars:
        return True, "large_image_on_low_text_page"

    if not signal and image.get("area_ratio", 0.0) >= max(settings.ocr_image_area_threshold, 0.3):
        return True, "large_embedded_image_region"

    return False, ""


def _make_ocr_element(
    page_number: int,
    bbox: tuple[float, float, float, float],
    text: str,
    source: str,
    trigger: str,
    engine: str,
    element_id: str,
    parent_element_id: str = "",
) -> dict:
    return {
        "element_id": element_id,
        "type": "ocr_text",
        "bbox": bbox,
        "page_number": page_number,
        "text": text,
        "ocr_source": source,
        "ocr_trigger": trigger,
        "ocr_engine": engine,
        "parent_element_id": parent_element_id,
        "sort_weight": 1,
    }


def _extract_tables(page: fitz.Page, page_number: int, text_blocks: list[dict]) -> list[dict]:
    try:
        table_finder = page.find_tables()
    except Exception:
        return []

    tables = []

    for table_index, table in enumerate(getattr(table_finder, "tables", [])):
        rows = []
        for raw_row in table.extract() or []:
            cleaned_row = [_clean_cell(cell) for cell in raw_row]
            if any(cell for cell in cleaned_row):
                rows.append(cleaned_row)

        if not rows:
            continue

        bbox = _bbox_to_tuple(table.bbox)
        above_blocks, below_blocks = _find_nearby_text_blocks(bbox, text_blocks)
        caption_text, caption_block_id = _pick_caption_text("table", above_blocks, below_blocks)

        headers = rows[0] if rows else []
        data_rows = rows[1:] if len(rows) > 1 else []

        tables.append({
            "element_id": f"page_{page_number}_table_{table_index}",
            "type": "table",
            "bbox": bbox,
            "page_number": page_number,
            "caption_text": caption_text,
            "headers": headers,
            "rows": data_rows,
            "context_before": _join_blocks_text(above_blocks, exclude_id=caption_block_id),
            "context_after": _join_blocks_text(below_blocks, exclude_id=caption_block_id),
            "sort_weight": 0,
        })

    return tables


def _extract_images(
    page: fitz.Page,
    page_number: int,
    text_blocks: list[dict],
    page_text: str,
    settings: ParserSettings,
) -> tuple[list[dict], list[dict]]:
    if not settings.image_extraction_enabled:
        return [], []

    page_area = max(1.0, page.rect.width * page.rect.height)

    try:
        image_infos = page.get_image_info(xrefs=True)
    except TypeError:
        image_infos = page.get_image_info()

    images = []
    ocr_elements = []
    seen = set()

    for image_index, info in enumerate(image_infos):
        bbox = _bbox_to_tuple(info["bbox"])
        dedupe_key = (
            round(bbox[0], 1),
            round(bbox[1], 1),
            round(bbox[2], 1),
            round(bbox[3], 1),
            info.get("xref"),
        )
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        area_ratio = round(_bbox_area(bbox) / page_area, 4)
        above_blocks, below_blocks = _find_nearby_text_blocks(bbox, text_blocks)
        caption_text, caption_block_id = _pick_caption_text("image", above_blocks, below_blocks)
        nearby_before = _join_blocks_text(
            above_blocks,
            exclude_id=caption_block_id,
            limit=settings.ocr_image_context_window,
        )
        nearby_after = _join_blocks_text(
            below_blocks,
            exclude_id=caption_block_id,
            limit=settings.ocr_image_context_window,
        )

        if (
            caption_text
            and len(caption_text.split()) <= 2
            and caption_text.upper() == caption_text
            and not CAPTION_PREFIX_RE.match(caption_text)
        ):
            caption_text = ""

        caption_like = _caption_prefix_matches("image", caption_text)

        if area_ratio < 0.02 and not caption_like:
            continue

        if not caption_like and not nearby_before and not nearby_after and area_ratio < 0.1:
            continue

        if any(_bbox_overlap_ratio(existing["bbox"], bbox) >= 0.85 for existing in images):
            continue

        image = {
            "element_id": f"page_{page_number}_image_{image_index}",
            "type": "image",
            "bbox": bbox,
            "page_number": page_number,
            "caption_text": caption_text,
            "context_before": nearby_before,
            "context_after": nearby_after,
            "image_width": int(info.get("width", 0)),
            "image_height": int(info.get("height", 0)),
            "image_xref": int(info.get("xref", info.get("number", image_index))),
            "area_ratio": area_ratio,
            "sort_weight": 0,
        }
        images.append(image)

        should_run_image_ocr, trigger = _should_run_image_ocr(image, page_text, settings)
        if not should_run_image_ocr:
            continue

        ocr_result = ocr_image_region(page, bbox, settings)
        if not ocr_result.text:
            continue

        reference_text = " ".join(
            filter(
                None,
                [
                    caption_text,
                    nearby_before,
                    nearby_after,
                    page_text,
                ],
            )
        )
        prepared_ocr_text = _prepare_ocr_text(
            ocr_result.text,
            reference_text=reference_text,
            min_chars=settings.ocr_image_min_output_chars,
        )
        if not prepared_ocr_text:
            continue

        image["ocr_text"] = prepared_ocr_text
        image["ocr_engine"] = ocr_result.engine
        image["ocr_trigger"] = trigger

        ocr_elements.append(
            _make_ocr_element(
                page_number=page_number,
                bbox=bbox,
                text=prepared_ocr_text,
                source="image_region",
                trigger=trigger,
                engine=ocr_result.engine,
                element_id=f"{image['element_id']}__ocr",
                parent_element_id=image["element_id"],
            )
        )

    return images, ocr_elements


def _filter_text_blocks(
    text_blocks: list[dict],
    structured_elements: list[dict],
) -> list[dict]:
    if not structured_elements:
        return text_blocks

    structured_bboxes = [element["bbox"] for element in structured_elements]
    filtered = []

    for block in text_blocks:
        overlap = max((_bbox_overlap_ratio(block["bbox"], bbox) for bbox in structured_bboxes), default=0.0)
        if overlap >= 0.6:
            continue
        filtered.append(block)

    return filtered


def _assign_section_titles(elements: list[dict], carried_section_title: str) -> tuple[list[dict], str]:
    current_section_title = carried_section_title

    for order, element in enumerate(elements):
        element["order"] = order
        if element["type"] == "text" and element.get("role") == "heading":
            current_section_title = element["text"]

        element["section_title"] = current_section_title

    return elements, current_section_title


def load_pdf_document(pdf_path: str | Path, parser_settings: ParserSettings | None = None) -> dict:
    pdf_path = Path(pdf_path)
    settings = parser_settings or get_parser_settings()

    if not pdf_path.exists():
        raise FileNotFoundError(f"File not found: {pdf_path}")

    pages = []
    carried_section_title = ""

    with fitz.open(pdf_path) as doc:
        print(f"Total pages: {len(doc)}")

        for page_index, page in enumerate(doc):
            page_number = page_index + 1
            page_text = clean_text(page.get_text("text"))
            text_blocks = _extract_text_blocks(page, page_number)
            tables = _extract_tables(page, page_number, text_blocks)
            images, image_ocr_elements = _extract_images(
                page,
                page_number,
                text_blocks,
                page_text,
                settings,
            )
            page_ocr_elements = []

            should_run_page_ocr, page_ocr_trigger = _should_run_page_ocr(
                page_text=page_text,
                text_blocks=text_blocks,
                images=images,
                page=page,
                settings=settings,
            )
            page_ocr_text = ""
            if should_run_page_ocr:
                ocr_result = ocr_page(page, settings)
                prepared_ocr_text = _prepare_ocr_text(
                    ocr_result.text,
                    reference_text=page_text,
                    min_chars=settings.ocr_min_output_chars,
                )
                if prepared_ocr_text:
                    page_ocr_text = prepared_ocr_text
                    page_ocr_elements.append(
                        _make_ocr_element(
                            page_number=page_number,
                            bbox=(0.0, 0.0, float(page.rect.width), float(page.rect.height)),
                            text=prepared_ocr_text,
                            source="page_fallback",
                            trigger=page_ocr_trigger,
                            engine=ocr_result.engine,
                            element_id=f"page_{page_number}_ocr_0",
                        )
                    )
            filtered_text_blocks = _filter_text_blocks(text_blocks, tables)
            ordered_elements = _order_page_elements(
                filtered_text_blocks + tables + images + image_ocr_elements + page_ocr_elements,
                page_width=float(page.rect.width),
            )
            elements, carried_section_title = _assign_section_titles(
                ordered_elements,
                carried_section_title,
            )

            pages.append({
                "page_number": page_number,
                "width": float(page.rect.width),
                "height": float(page.rect.height),
                "text": page_text,
                "ocr_text": page_ocr_text,
                "elements": elements,
            })

    return {
        "source_file": str(pdf_path),
        "pages": pages,
    }
