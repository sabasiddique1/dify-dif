from __future__ import annotations

from pathlib import Path
import re


def _count_words(text: str) -> int:
    return len(text.split())


def _split_long_unit(unit: str, max_words: int) -> list[str]:
    words = unit.split()
    if len(words) <= max_words:
        return [unit]

    pieces = []
    for start in range(0, len(words), max_words):
        piece_words = words[start:start + max_words]
        if piece_words:
            pieces.append(" ".join(piece_words))

    return pieces


def _split_into_units(text: str, max_words: int) -> list[str]:
    text = text.strip()
    if not text:
        return []

    raw_units = []
    paragraphs = re.split(r"\n\s*\n", text)

    for paragraph in paragraphs:
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue

        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            raw_units.extend(_split_long_unit(sentence, max_words))

    return raw_units


def _collect_overlap_units(units: list[str], overlap_words: int) -> list[str]:
    if overlap_words <= 0:
        return []

    overlap_units = []
    word_total = 0

    for unit in reversed(units):
        unit_words = _count_words(unit)
        if overlap_units and word_total + unit_words > overlap_words:
            break
        if unit_words > overlap_words and not overlap_units:
            break

        overlap_units.insert(0, unit)
        word_total += unit_words

    return overlap_units


def chunk_text(text: str, chunk_size: int = 220, overlap: int = 40) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    units = _split_into_units(text, max_words=chunk_size)
    if not units:
        return []

    chunks = []
    current_units = []
    current_words = 0

    for unit in units:
        unit_words = _count_words(unit)

        if current_units and current_words + unit_words > chunk_size:
            chunks.append(" ".join(current_units).strip())
            current_units = _collect_overlap_units(current_units, overlap)
            current_words = sum(_count_words(item) for item in current_units)

            while current_units and current_words + unit_words > chunk_size:
                current_words -= _count_words(current_units[0])
                current_units.pop(0)

        current_units.append(unit)
        current_words += unit_words

    if current_units:
        chunks.append(" ".join(current_units).strip())

    return chunks


def _bbox_to_string(bbox: tuple[float, float, float, float] | None) -> str:
    if not bbox:
        return ""
    return ",".join(f"{value:.2f}" for value in bbox)


def _union_bboxes(bboxes: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float] | None:
    if not bboxes:
        return None

    return (
        min(bbox[0] for bbox in bboxes),
        min(bbox[1] for bbox in bboxes),
        max(bbox[2] for bbox in bboxes),
        max(bbox[3] for bbox in bboxes),
    )


def _compact_metadata(metadata: dict) -> dict:
    compact = {}

    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                continue
            compact[key] = stripped
            continue

        compact[key] = value

    return compact


def _format_text_chunk(chunk_text_value: str, section_title: str) -> str:
    if section_title:
        return f"Section: {section_title}\n\n{chunk_text_value}"
    return chunk_text_value


def _format_row(headers: list[str], row: list[str]) -> str:
    parts = []

    for index, cell in enumerate(row):
        if not cell:
            continue

        header = headers[index] if index < len(headers) and headers[index] else f"column_{index + 1}"
        parts.append(f"{header}: {cell}")

    return "; ".join(parts)


def _format_table_parent_chunk(element: dict) -> str:
    parts = ["Table chunk"]

    if element.get("section_title"):
        parts.append(f"Section: {element['section_title']}")
    parts.append(f"Page: {element['page_number']}")

    if element.get("caption_text"):
        parts.append(f"Table title: {element['caption_text']}")
    if element.get("context_before"):
        parts.append(f"Context before table: {element['context_before']}")

    headers = element.get("headers", [])
    if headers:
        parts.append("Headers: " + " | ".join(header or f"column_{index + 1}" for index, header in enumerate(headers)))

    row_lines = []
    for row_index, row in enumerate(element.get("rows", []), start=1):
        row_text = _format_row(headers, row)
        if row_text:
            row_lines.append(f"Row {row_index}: {row_text}")

    if row_lines:
        parts.append("Rows:\n" + "\n".join(row_lines))

    if element.get("context_after"):
        parts.append(f"Context after table: {element['context_after']}")

    return "\n\n".join(parts)


def _format_table_window_chunk(
    element: dict,
    rows: list[list[str]],
    row_start: int,
    row_end: int,
) -> str:
    parts = ["Table row window chunk"]

    if element.get("section_title"):
        parts.append(f"Section: {element['section_title']}")
    parts.append(f"Page: {element['page_number']}")
    parts.append(f"Rows covered: {row_start}-{row_end}")

    if element.get("caption_text"):
        parts.append(f"Table title: {element['caption_text']}")
    if element.get("context_before"):
        parts.append(f"Context before table: {element['context_before']}")

    headers = element.get("headers", [])
    if headers:
        parts.append("Headers: " + " | ".join(header or f"column_{index + 1}" for index, header in enumerate(headers)))

    row_lines = []
    for row_offset, row in enumerate(rows, start=row_start):
        row_text = _format_row(headers, row)
        if row_text:
            row_lines.append(f"Row {row_offset}: {row_text}")

    if row_lines:
        parts.append("Rows:\n" + "\n".join(row_lines))

    if element.get("context_after"):
        parts.append(f"Context after table: {element['context_after']}")

    return "\n\n".join(parts)


def _infer_image_subtype(element: dict) -> str:
    signal = " ".join(filter(None, [
        element.get("caption_text", ""),
        element.get("context_before", ""),
        element.get("context_after", ""),
    ])).lower()

    if "chart" in signal or "graph" in signal:
        return "chart"
    if "figure" in signal or "fig." in signal or "diagram" in signal:
        return "figure"
    return "image"


def _format_image_chunk(element: dict) -> str:
    chunk_type = _infer_image_subtype(element)
    parts = [f"{chunk_type.title()} chunk"]

    if element.get("section_title"):
        parts.append(f"Section: {element['section_title']}")
    parts.append(f"Page: {element['page_number']}")

    if element.get("caption_text"):
        parts.append(f"Caption: {element['caption_text']}")
    if element.get("context_before"):
        parts.append(f"Nearby text before {chunk_type}: {element['context_before']}")
    if element.get("context_after"):
        parts.append(f"Nearby text after {chunk_type}: {element['context_after']}")
    if element.get("ocr_text"):
        parts.append(f"OCR text from {chunk_type}: {element['ocr_text']}")
    if element.get("ocr_trigger"):
        parts.append(f"OCR trigger: {element['ocr_trigger']}")

    parts.append(
        "Image metadata: "
        f"width={element.get('image_width', 0)}, "
        f"height={element.get('image_height', 0)}, "
        f"area_ratio={element.get('area_ratio', 0.0)}"
    )

    return "\n\n".join(parts)


def _format_ocr_chunk(element: dict) -> str:
    parts = ["OCR text chunk"]

    if element.get("section_title"):
        parts.append(f"Section: {element['section_title']}")
    parts.append(f"Page: {element['page_number']}")

    if element.get("ocr_source"):
        parts.append(f"OCR source: {element['ocr_source']}")
    if element.get("ocr_trigger"):
        parts.append(f"OCR trigger: {element['ocr_trigger']}")
    if element.get("ocr_engine"):
        parts.append(f"OCR engine: {element['ocr_engine']}")
    if element.get("parent_element_id"):
        parts.append(f"Parent element: {element['parent_element_id']}")

    parts.append(element["text"])
    return "\n\n".join(parts)


def _make_chunk(chunk_id: str, text: str, metadata: dict) -> dict:
    return {
        "id": chunk_id,
        "text": text.strip(),
        "metadata": _compact_metadata(metadata),
    }


def build_document_chunks(
    document: dict,
    text_chunk_size: int = 220,
    text_overlap: int = 40,
    table_row_window: int = 5,
) -> list[dict]:
    source_file = document["source_file"]
    file_stem = Path(source_file).stem.replace(" ", "_").lower()
    chunks = []

    def add_chunk(text: str, metadata: dict) -> None:
        chunk_id = metadata["chunk_id"]
        chunks.append(_make_chunk(chunk_id=chunk_id, text=text, metadata=metadata))

    def flush_text_group(text_group: list[dict]) -> None:
        if not text_group:
            return

        section_title = text_group[0].get("section_title", "")
        page_number = text_group[0]["page_number"]
        group_text = "\n\n".join(element["text"] for element in text_group)
        group_bbox = _union_bboxes([element["bbox"] for element in text_group])
        text_chunks = chunk_text(group_text, chunk_size=text_chunk_size, overlap=text_overlap)

        for local_index, text_chunk_value in enumerate(text_chunks):
            chunk_id = f"{file_stem}__text__p{page_number}__{len(chunks)}"
            add_chunk(
                text=_format_text_chunk(text_chunk_value, section_title),
                metadata={
                    "chunk_id": chunk_id,
                    "parent_id": "",
                    "chunk_type": "text",
                    "source_file": source_file,
                    "page_number": page_number,
                    "page_number_start": page_number,
                    "page_number_end": page_number,
                    "section_title": section_title,
                    "bbox": _bbox_to_string(group_bbox),
                    "local_index": local_index,
                },
            )

    for page in document["pages"]:
        page_elements = sorted(page["elements"], key=lambda element: element["order"])
        text_group = []

        for element in page_elements:
            if element["type"] == "text" and element.get("role") != "heading":
                text_group.append(element)
                continue

            flush_text_group(text_group)
            text_group = []

            if element["type"] == "table":
                table_base_id = f"{file_stem}__{element['element_id']}"
                parent_id = f"{table_base_id}__parent"
                headers_text = " | ".join(header or f"column_{index + 1}" for index, header in enumerate(element.get("headers", [])))

                add_chunk(
                    text=_format_table_parent_chunk(element),
                    metadata={
                        "chunk_id": parent_id,
                        "parent_id": parent_id,
                        "chunk_type": "table_parent",
                        "source_file": source_file,
                        "page_number": element["page_number"],
                        "page_number_start": element["page_number"],
                        "page_number_end": element["page_number"],
                        "section_title": element.get("section_title", ""),
                        "table_id": table_base_id,
                        "bbox": _bbox_to_string(element["bbox"]),
                        "caption_text": element.get("caption_text", ""),
                        "headers": headers_text,
                    },
                )

                rows = element.get("rows", [])
                if not rows:
                    continue

                for row_start in range(0, len(rows), table_row_window):
                    row_window = rows[row_start:row_start + table_row_window]
                    row_end = row_start + len(row_window)
                    chunk_id = f"{table_base_id}__rows__{row_start}_{row_end}"
                    add_chunk(
                        text=_format_table_window_chunk(
                            element=element,
                            rows=row_window,
                            row_start=row_start + 1,
                            row_end=row_end,
                        ),
                        metadata={
                            "chunk_id": chunk_id,
                            "parent_id": parent_id,
                            "chunk_type": "table_rows",
                            "source_file": source_file,
                            "page_number": element["page_number"],
                            "page_number_start": element["page_number"],
                            "page_number_end": element["page_number"],
                            "section_title": element.get("section_title", ""),
                            "table_id": table_base_id,
                            "bbox": _bbox_to_string(element["bbox"]),
                            "caption_text": element.get("caption_text", ""),
                            "headers": headers_text,
                            "row_start": row_start + 1,
                            "row_end": row_end,
                        },
                    )

            elif element["type"] == "image":
                chunk_type = _infer_image_subtype(element)
                chunk_id = f"{file_stem}__{element['element_id']}__{chunk_type}"
                add_chunk(
                    text=_format_image_chunk(element),
                    metadata={
                        "chunk_id": chunk_id,
                        "parent_id": "",
                        "chunk_type": chunk_type,
                        "source_file": source_file,
                        "page_number": element["page_number"],
                        "page_number_start": element["page_number"],
                        "page_number_end": element["page_number"],
                        "section_title": element.get("section_title", ""),
                        "image_id": element["element_id"],
                        "bbox": _bbox_to_string(element["bbox"]),
                        "caption_text": element.get("caption_text", ""),
                        "image_xref": element.get("image_xref", 0),
                        "ocr_source": "image_region" if element.get("ocr_text") else "",
                        "ocr_engine": element.get("ocr_engine", ""),
                        "ocr_trigger": element.get("ocr_trigger", ""),
                    },
                )

            elif element["type"] == "ocr_text":
                chunk_id = f"{file_stem}__{element['element_id']}__ocr"
                add_chunk(
                    text=_format_ocr_chunk(element),
                    metadata={
                        "chunk_id": chunk_id,
                        "parent_id": "",
                        "chunk_type": "ocr_text",
                        "source_file": source_file,
                        "page_number": element["page_number"],
                        "page_number_start": element["page_number"],
                        "page_number_end": element["page_number"],
                        "section_title": element.get("section_title", ""),
                        "bbox": _bbox_to_string(element["bbox"]),
                        "parent_element_id": element.get("parent_element_id", ""),
                        "ocr_source": element.get("ocr_source", ""),
                        "ocr_engine": element.get("ocr_engine", ""),
                        "ocr_trigger": element.get("ocr_trigger", ""),
                    },
                )

        flush_text_group(text_group)

    for chunk_index, chunk in enumerate(chunks):
        chunk["metadata"]["chunk_index"] = chunk_index

    return chunks
