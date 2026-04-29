from dataclasses import dataclass
import os
from pathlib import Path

PDF_DIR = Path("./data/raw/pdfs")

PDF_FILES = [
    "./data/raw/pdfs/ambassador program rules .pdf",
    "./data/raw/pdfs/Ashe leaning 2.pdf",
    "./data/raw/pdfs/Ashe training 1.pdf",
    "./data/raw/pdfs/coaching program R2D.pdf",
    "./data/raw/pdfs/community guide lines R2D.pdf",
]


def _get_bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default

    try:
        return int(value.strip())
    except ValueError:
        return default


def _get_float_env(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default

    try:
        return float(value.strip())
    except ValueError:
        return default


def _get_csv_ints_env(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    value = os.getenv(name)
    if value is None:
        return default

    numbers = []
    for item in value.split(","):
        stripped = item.strip()
        if not stripped:
            continue
        try:
            numbers.append(int(stripped))
        except ValueError:
            return default

    return tuple(numbers) if numbers else default


@dataclass(frozen=True)
class ParserSettings:
    image_extraction_enabled: bool = True
    ocr_enabled: bool = False
    ocr_mode: str = "auto"
    image_ocr_enabled: bool = False
    ocr_languages: str = "eng"
    ocr_dpi: int = 300
    ocr_tessdata_dir: str = ""
    ocr_page_min_chars: int = 80
    ocr_page_density_threshold: float = 0.0008
    ocr_page_image_coverage_threshold: float = 0.55
    ocr_image_area_threshold: float = 0.12
    ocr_min_output_chars: int = 20
    ocr_image_min_output_chars: int = 8
    ocr_image_context_window: int = 2


@dataclass(frozen=True)
class RetrievalBackendSettings:
    backend: str = "llamaindex"
    db_path: str = "data/vectordb"
    collection_name: str = "rag_chunks"
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    llamaindex_storage_dir: str = "data/llamaindex_storage"
    llamaindex_similarity_top_k: int = 8
    llamaindex_chunk_sizes: tuple[int, ...] = (2048, 768, 256)
    llamaindex_use_llamaparse: bool = True
    llamaindex_fallback_to_legacy: bool = True
    llama_parse_api_key: str = ""
    llama_parse_result_type: str = "markdown"
    llama_parse_language: str = "en"
    llama_parse_parsing_instruction: str = ""
    llama_parse_split_by_page: bool = True
    llama_parse_verbose: bool = False


def get_parser_settings() -> ParserSettings:
    return ParserSettings(
        image_extraction_enabled=_get_bool_env("RAG_IMAGE_EXTRACTION_ENABLED", True),
        ocr_enabled=_get_bool_env("RAG_OCR_ENABLED", False),
        ocr_mode=os.getenv("RAG_OCR_MODE", "auto").strip().lower() or "auto",
        image_ocr_enabled=_get_bool_env("RAG_IMAGE_OCR_ENABLED", False),
        ocr_languages=os.getenv("RAG_OCR_LANGUAGES", "eng").strip() or "eng",
        ocr_dpi=_get_int_env("RAG_OCR_DPI", 300),
        ocr_tessdata_dir=os.getenv("RAG_OCR_TESSDATA_DIR", os.getenv("TESSDATA_PREFIX", "")).strip(),
        ocr_page_min_chars=_get_int_env("RAG_OCR_PAGE_MIN_CHARS", 80),
        ocr_page_density_threshold=_get_float_env("RAG_OCR_PAGE_DENSITY_THRESHOLD", 0.0008),
        ocr_page_image_coverage_threshold=_get_float_env("RAG_OCR_PAGE_IMAGE_COVERAGE_THRESHOLD", 0.55),
        ocr_image_area_threshold=_get_float_env("RAG_OCR_IMAGE_AREA_THRESHOLD", 0.12),
        ocr_min_output_chars=_get_int_env("RAG_OCR_MIN_OUTPUT_CHARS", 20),
        ocr_image_min_output_chars=_get_int_env("RAG_OCR_IMAGE_MIN_OUTPUT_CHARS", 8),
        ocr_image_context_window=_get_int_env("RAG_OCR_IMAGE_CONTEXT_WINDOW", 2),
    )


def get_retrieval_backend_settings() -> RetrievalBackendSettings:
    return RetrievalBackendSettings(
        backend=os.getenv("RAG_RETRIEVAL_BACKEND", "llamaindex").strip().lower() or "llamaindex",
        db_path=os.getenv("RAG_VECTOR_DB_PATH", "data/vectordb").strip() or "data/vectordb",
        collection_name=os.getenv("RAG_VECTOR_COLLECTION", "rag_chunks").strip() or "rag_chunks",
        embedding_model_name=os.getenv("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5").strip() or "BAAI/bge-small-en-v1.5",
        llamaindex_storage_dir=os.getenv("RAG_LLAMAINDEX_STORAGE_DIR", "data/llamaindex_storage").strip() or "data/llamaindex_storage",
        llamaindex_similarity_top_k=_get_int_env("RAG_LLAMAINDEX_SIMILARITY_TOP_K", 8),
        llamaindex_chunk_sizes=_get_csv_ints_env("RAG_LLAMAINDEX_CHUNK_SIZES", (2048, 768, 256)),
        llamaindex_use_llamaparse=_get_bool_env("RAG_LLAMA_PARSE_ENABLED", True),
        llamaindex_fallback_to_legacy=_get_bool_env("RAG_LLAMAINDEX_FALLBACK_TO_LEGACY", True),
        llama_parse_api_key=(
            os.getenv("LLAMA_CLOUD_API_KEY", "").strip()
            or os.getenv("LLAMA_PARSE_API_KEY", "").strip()
        ),
        llama_parse_result_type=os.getenv("RAG_LLAMA_PARSE_RESULT_TYPE", "markdown").strip() or "markdown",
        llama_parse_language=os.getenv("RAG_LLAMA_PARSE_LANGUAGE", "en").strip() or "en",
        llama_parse_parsing_instruction=os.getenv("RAG_LLAMA_PARSE_INSTRUCTION", "").strip(),
        llama_parse_split_by_page=_get_bool_env("RAG_LLAMA_PARSE_SPLIT_BY_PAGE", True),
        llama_parse_verbose=_get_bool_env("RAG_LLAMA_PARSE_VERBOSE", False),
    )


def get_pdf_files(use_manual_list: bool = False):
    if use_manual_list:
        return PDF_FILES
    return [str(path) for path in sorted(PDF_DIR.glob("*.pdf"))]
