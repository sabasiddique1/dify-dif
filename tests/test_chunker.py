from app.chunker import build_document_chunks, chunk_text


def test_chunk_text_returns_multiple_chunks_for_long_text():
    text = " ".join(["hello"] * 300)
    chunks = chunk_text(text, chunk_size=100, overlap=20)

    assert len(chunks) > 1


def test_chunk_text_prefers_sentence_boundaries():
    text = (
        "Pickleball was invented in 1965 on Bainbridge Island, Washington. "
        "It was created by Joel Pritchard, Bill Bell, and Barney McCallum. "
        "The game started as a family activity on a badminton court."
    )

    chunks = chunk_text(text, chunk_size=15, overlap=4)

    assert len(chunks) == 3
    assert all(chunk.endswith((".", "!", "?")) for chunk in chunks)


def test_chunk_text_keeps_sentence_overlap_natural():
    text = (
        "Sentence one ends here. "
        "Sentence two gives more detail. "
        "Sentence three closes the example."
    )

    chunks = chunk_text(text, chunk_size=7, overlap=4)

    assert len(chunks) == 3
    assert chunks[1].startswith("Sentence two gives more detail.")
    assert chunks[2].startswith("Sentence three closes the example.")


def test_build_document_chunks_creates_table_parent_and_rows():
    document = {
        "source_file": "sample.pdf",
        "pages": [
            {
                "page_number": 1,
                "elements": [
                    {
                        "type": "text",
                        "role": "paragraph",
                        "text": "Introductory paragraph.",
                        "bbox": (0.0, 0.0, 10.0, 10.0),
                        "page_number": 1,
                        "section_title": "Overview",
                        "order": 0,
                    },
                    {
                        "type": "table",
                        "element_id": "page_1_table_0",
                        "bbox": (0.0, 20.0, 100.0, 80.0),
                        "page_number": 1,
                        "section_title": "Overview",
                        "caption_text": "Table 1. Scores",
                        "headers": ["Name", "Score"],
                        "rows": [["Alice", "10"], ["Bob", "12"]],
                        "context_before": "Results are shown below.",
                        "context_after": "End of table.",
                        "order": 1,
                    },
                ],
            }
        ],
    }

    chunks = build_document_chunks(document, text_chunk_size=50, text_overlap=10, table_row_window=1)
    chunk_types = [chunk["metadata"]["chunk_type"] for chunk in chunks]

    assert "table_parent" in chunk_types
    assert "table_rows" in chunk_types


def test_build_document_chunks_creates_image_chunk():
    document = {
        "source_file": "sample.pdf",
        "pages": [
            {
                "page_number": 2,
                "elements": [
                    {
                        "type": "image",
                        "element_id": "page_2_image_0",
                        "bbox": (0.0, 0.0, 50.0, 50.0),
                        "page_number": 2,
                        "section_title": "Figures",
                        "caption_text": "Figure 1. Court layout",
                        "context_before": "See the court diagram below.",
                        "context_after": "This figure shows the line markings.",
                        "image_width": 100,
                        "image_height": 100,
                        "image_xref": 1,
                        "area_ratio": 0.2,
                        "order": 0,
                    }
                ],
            }
        ],
    }

    chunks = build_document_chunks(document)

    assert len(chunks) == 1
    assert chunks[0]["metadata"]["chunk_type"] == "figure"


def test_build_document_chunks_creates_ocr_chunk():
    document = {
        "source_file": "sample.pdf",
        "pages": [
            {
                "page_number": 3,
                "elements": [
                    {
                        "type": "ocr_text",
                        "element_id": "page_3_ocr_0",
                        "bbox": (0.0, 0.0, 100.0, 100.0),
                        "page_number": 3,
                        "text": "Recovered text from OCR fallback.",
                        "ocr_source": "page_fallback",
                        "ocr_trigger": "empty_text_extraction",
                        "ocr_engine": "pytesseract",
                        "parent_element_id": "",
                        "section_title": "Appendix",
                        "order": 0,
                    }
                ],
            }
        ],
    }

    chunks = build_document_chunks(document)

    assert len(chunks) == 1
    assert chunks[0]["metadata"]["chunk_type"] == "ocr_text"
    assert chunks[0]["metadata"]["ocr_source"] == "page_fallback"
