import sys
import types
from types import SimpleNamespace

fake_pymupdf = types.ModuleType("pymupdf")
fake_pymupdf.Page = object
sys.modules.setdefault("pymupdf", fake_pymupdf)

fake_ocr_module = types.ModuleType("app.ocr")
fake_ocr_module.ocr_image_region = lambda *args, **kwargs: None
fake_ocr_module.ocr_page = lambda *args, **kwargs: None
sys.modules.setdefault("app.ocr", fake_ocr_module)

from app.llamaindex_backend import (
    _ExpandedNode,
    _extract_chart_summary,
    _infer_chunk_type,
    _normalize_metadata,
    LlamaIndexRetriever,
)


def test_infer_chunk_type_detects_chart_and_table_signals():
    assert _infer_chunk_type("Figure 2. Satisfaction chart with pie slices", {}) == "chart"
    assert _infer_chunk_type("Table 1\n| Category | Value |", {}) == "table"
    assert _infer_chunk_type("Caption: Figure 4-1", {}) == "figure"


def test_infer_chunk_type_detects_structured_chart_summary():
    assert _infer_chunk_type(
        "Structured chart summary\n- very good = 47%",
        {"chart_summary": True},
    ) == "chart"


def test_normalize_metadata_flattens_lists_and_paths():
    metadata = _normalize_metadata({
        "source_file": "data/raw/pdfs/example.pdf",
        "headers": ["Category", "Value"],
        "blank": "   ",
        "page_number": 2,
    })

    assert metadata["headers"] == "Category | Value"
    assert "blank" not in metadata
    assert metadata["page_number"] == 2


def test_extract_chart_summary_builds_structured_pairs():
    text = """
    Satisfaction rating to new product
    20% very good

    | Image business | good | 47% |
    | 1) Scanner class | 26% | details |
    """

    summary = _extract_chart_summary(text)

    assert "Structured chart summary" in summary
    assert "very good = 20%" in summary
    assert "good = 47%" in summary
    assert "Scanner class = 26%" in summary


def test_retriever_falls_back_to_legacy_when_llamaindex_is_unavailable(monkeypatch):
    import app.retriever as retriever_module

    class FakeEmbedder:
        def __init__(self, *args, **kwargs):
            pass

    class FakeStore:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(
        retriever_module,
        "get_retrieval_backend_settings",
        lambda: SimpleNamespace(
            backend="llamaindex",
            llamaindex_fallback_to_legacy=True,
            embedding_model_name="BAAI/bge-small-en-v1.5",
            db_path="data/vectordb",
            collection_name="rag_chunks",
        ),
    )
    monkeypatch.setattr(retriever_module, "is_llamaindex_available", lambda: False)
    monkeypatch.setattr(retriever_module, "Embedder", FakeEmbedder)
    monkeypatch.setattr(retriever_module, "VectorStore", FakeStore)

    retriever = retriever_module.Retriever()

    assert retriever.backend == "legacy"
    assert retriever._llama_retriever is None


def test_rerank_nodes_prefers_supported_source_chunks():
    retriever = object.__new__(LlamaIndexRetriever)

    def make_item(node_id, text, metadata, score):
        return SimpleNamespace(node=_ExpandedNode(node_id, text, metadata), score=score)

    candidates = [
        make_item(
            "sv600_title",
            "Satisfaction rating to new product",
            {"chunk_type": "table", "source_file": "sv600.pdf", "page_number": 1, "parser_backend": "llamaparse"},
            0.39,
        ),
        make_item(
            "sv600_chart",
            "Structured chart summary\n- very good = 20%\n- good = 47%",
            {"chunk_type": "chart", "source_file": "sv600.pdf", "page_number": 1, "parser_backend": "llamaparse"},
            0.37,
        ),
        make_item(
            "other_chart",
            "A.47 Winning the game",
            {"chunk_type": "chart", "source_file": "rulebook.pdf", "page_number": 85, "parser_backend": "llamaparse"},
            0.38,
        ),
    ]

    ranked = retriever._rerank_nodes(
        "What percentage of users rated the product as very good?",
        candidates,
        top_k=3,
    )

    assert ranked[0].node.metadata["source_file"] == "sv600.pdf"
    assert ranked[1].node.metadata["source_file"] == "sv600.pdf"
