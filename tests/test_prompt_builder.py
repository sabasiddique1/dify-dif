from app.prompt_builder import build_prompt


def test_build_prompt_contains_query_and_context():
    query = "What data do you collect?"
    documents = ["We collect email.", "We collect payment info."]
    prompt = build_prompt(query, documents)

    assert "What data do you collect?" in prompt
    assert "We collect email." in prompt
    assert "We collect payment info." in prompt


def test_build_prompt_includes_metadata_labels():
    query = "What does the table say?"
    documents = ["Headers: Name | Score"]
    metadatas = [{"chunk_type": "table_parent", "page_number": 3, "section_title": "Results"}]

    prompt = build_prompt(query, documents, metadatas)

    assert "type=table_parent" in prompt
    assert "page=3" in prompt
    assert "section=Results" in prompt


def test_build_prompt_includes_ocr_labels():
    prompt = build_prompt(
        "What did OCR recover?",
        ["Recovered text from OCR fallback."],
        [{"chunk_type": "ocr_text", "page_number": 1, "ocr_source": "page_fallback", "ocr_engine": "pytesseract"}],
    )

    assert "type=ocr_text" in prompt
    assert "ocr=page_fallback" in prompt
    assert "ocr_engine=pytesseract" in prompt


def test_build_prompt_includes_parser_and_retrieval_backend_labels():
    prompt = build_prompt(
        "What did the parser preserve?",
        ["Structured markdown content."],
        [{
            "chunk_type": "text",
            "page_number": 2,
            "parser_backend": "llamaparse",
            "retrieval_backend": "llamaindex",
        }],
    )

    assert "parser=llamaparse" in prompt
    assert "retrieval=llamaindex" in prompt


def test_build_prompt_groups_same_source_together():
    prompt = build_prompt(
        "What does the chart say?",
        ["other source chunk", "sv600 title chunk", "sv600 value chunk"],
        [
            {"chunk_type": "table", "page_number": 2, "source_file": "other.pdf"},
            {"chunk_type": "table", "page_number": 1, "source_file": "sv600.pdf"},
            {"chunk_type": "chart", "page_number": 1, "source_file": "sv600.pdf", "retrieval_expansion": "same_page"},
        ],
    )

    other_pos = prompt.index("other source chunk")
    sv600_title_pos = prompt.index("sv600 title chunk")
    sv600_value_pos = prompt.index("sv600 value chunk")

    assert other_pos < sv600_title_pos < sv600_value_pos
    assert "expand=same_page" in prompt
