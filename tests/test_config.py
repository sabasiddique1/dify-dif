from app.config import get_parser_settings, get_retrieval_backend_settings


def test_get_parser_settings_reads_env(monkeypatch):
    monkeypatch.setenv("RAG_OCR_ENABLED", "true")
    monkeypatch.setenv("RAG_OCR_MODE", "pytesseract")
    monkeypatch.setenv("RAG_IMAGE_EXTRACTION_ENABLED", "false")
    monkeypatch.setenv("RAG_IMAGE_OCR_ENABLED", "true")
    monkeypatch.setenv("RAG_OCR_PAGE_MIN_CHARS", "25")
    monkeypatch.setenv("RAG_OCR_PAGE_DENSITY_THRESHOLD", "0.0015")

    settings = get_parser_settings()

    assert settings.ocr_enabled is True
    assert settings.ocr_mode == "pytesseract"
    assert settings.image_extraction_enabled is False
    assert settings.image_ocr_enabled is True
    assert settings.ocr_page_min_chars == 25
    assert settings.ocr_page_density_threshold == 0.0015


def test_get_retrieval_backend_settings_reads_env(monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVAL_BACKEND", "llamaindex")
    monkeypatch.setenv("RAG_VECTOR_DB_PATH", "data/custom_vectordb")
    monkeypatch.setenv("RAG_LLAMAINDEX_STORAGE_DIR", "data/custom_storage")
    monkeypatch.setenv("RAG_LLAMAINDEX_SIMILARITY_TOP_K", "11")
    monkeypatch.setenv("RAG_LLAMAINDEX_CHUNK_SIZES", "1536,512,128")
    monkeypatch.setenv("RAG_LLAMA_PARSE_ENABLED", "true")
    monkeypatch.setenv("RAG_LLAMA_PARSE_SPLIT_BY_PAGE", "false")
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "llx-test-key")

    settings = get_retrieval_backend_settings()

    assert settings.backend == "llamaindex"
    assert settings.db_path == "data/custom_vectordb"
    assert settings.llamaindex_storage_dir == "data/custom_storage"
    assert settings.llamaindex_similarity_top_k == 11
    assert settings.llamaindex_chunk_sizes == (1536, 512, 128)
    assert settings.llamaindex_use_llamaparse is True
    assert settings.llama_parse_split_by_page is False
    assert settings.llama_parse_api_key == "llx-test-key"
