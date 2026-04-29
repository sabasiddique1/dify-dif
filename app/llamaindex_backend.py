from __future__ import annotations

from collections import Counter
from importlib import import_module
from pathlib import Path
import re
from types import SimpleNamespace

from app.chunker import build_document_chunks
from app.config import RetrievalBackendSettings, get_parser_settings, get_retrieval_backend_settings
from app.document_parser import load_pdf_document

VISUAL_TERMS = ("figure", "fig.", "chart", "graph", "diagram", "image", "caption", "percent", "%", "pie", "bar")
TABLE_TERMS = ("table", "row", "column", "header", "value", "entries")
CHART_RATING_TERMS = (
    "very good",
    "good",
    "average",
    "fair",
    "poor",
    "bad",
    "very bad",
    "excellent",
    "satisfaction",
    "rating",
)


def is_llamaindex_available() -> bool:
    required_modules = (
        "llama_index.core",
        "llama_index.embeddings.huggingface",
        "llama_index.vector_stores.chroma",
    )
    for module_name in required_modules:
        try:
            import_module(module_name)
        except ImportError:
            return False
    return True


def is_llamaparse_available() -> bool:
    try:
        import_module("llama_parse")
    except ImportError:
        return False
    return True


def _load_llamaindex_modules() -> dict:
    if not is_llamaindex_available():
        raise RuntimeError(
            "LlamaIndex dependencies are not installed. "
            "Install llama-index-core, llama-index-embeddings-huggingface, "
            "llama-index-vector-stores-chroma, and llama-parse to use this backend."
        )

    core_module = import_module("llama_index.core")
    schema_module = import_module("llama_index.core.schema")
    node_parser_module = import_module("llama_index.core.node_parser")
    retriever_module = import_module("llama_index.core.retrievers")
    embedding_module = import_module("llama_index.embeddings.huggingface")
    chroma_module = import_module("llama_index.vector_stores.chroma")

    return {
        "Document": getattr(core_module, "Document", getattr(schema_module, "Document")),
        "StorageContext": getattr(core_module, "StorageContext"),
        "VectorStoreIndex": getattr(core_module, "VectorStoreIndex"),
        "HierarchicalNodeParser": getattr(node_parser_module, "HierarchicalNodeParser"),
        "get_leaf_nodes": getattr(node_parser_module, "get_leaf_nodes"),
        "AutoMergingRetriever": getattr(retriever_module, "AutoMergingRetriever"),
        "HuggingFaceEmbedding": getattr(embedding_module, "HuggingFaceEmbedding"),
        "ChromaVectorStore": getattr(chroma_module, "ChromaVectorStore"),
    }


def _make_document(document_cls, text: str, metadata: dict, doc_id: str):
    try:
        return document_cls(text=text, metadata=metadata, id_=doc_id)
    except TypeError:
        return document_cls(text=text, metadata=metadata)


def _normalize_metadata(metadata: dict) -> dict:
    normalized = {}
    for key, value in (metadata or {}).items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            if isinstance(value, str) and not value.strip():
                continue
            normalized[key] = value
            continue
        if isinstance(value, Path):
            normalized[key] = str(value)
            continue
        if isinstance(value, (list, tuple, set)):
            joined = " | ".join(str(item).strip() for item in value if str(item).strip())
            if joined:
                normalized[key] = joined
            continue
        normalized[key] = str(value)
    return normalized


def _extract_page_number(metadata: dict, default: int) -> int:
    for key in ("page_number", "page", "page_num", "page_label"):
        value = metadata.get(key)
        if value is None:
            continue
        try:
            return int(str(value).strip())
        except ValueError:
            continue
    return default


def _infer_chunk_type(text: str, metadata: dict | None = None) -> str:
    metadata = metadata or {}
    existing = metadata.get("chunk_type")
    if existing:
        return existing

    signal = " ".join(
        filter(
            None,
            [
                text,
                metadata.get("section_title", ""),
                metadata.get("caption_text", ""),
                metadata.get("title", ""),
            ],
        )
    ).lower()

    if metadata.get("ocr_source"):
        return "ocr_text"
    if metadata.get("chart_summary"):
        return "chart"
    if "satisfaction rating" in signal and "%" in signal:
        return "chart"
    if signal.count("|") >= 4 or "table" in signal:
        return "table"
    if any(term in signal for term in ("chart", "pie chart", "bar chart", "graph")):
        return "chart"
    if any(term in signal for term in ("figure", "fig.", "diagram", "caption")):
        return "figure"
    if any(term in signal for term in ("image", "photo", "illustration")):
        return "image"
    return "text"


def _node_text(node) -> str:
    if hasattr(node, "get_content"):
        try:
            return node.get_content()
        except TypeError:
            return node.get_content(metadata_mode="none")
    return getattr(node, "text", "")


def _score_to_distance(score: float | None) -> float:
    if score is None:
        return 0.0
    try:
        value = float(score)
    except (TypeError, ValueError):
        return 0.0
    if 0.0 <= value <= 1.0:
        return 1.0 - value
    return -value


def _normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%]+", " ", (text or "").lower())).strip()


def _extract_query_terms(query: str) -> set[str]:
    stop_terms = {
        "what",
        "which",
        "show",
        "shown",
        "list",
        "all",
        "with",
        "their",
        "the",
        "is",
        "are",
        "in",
        "on",
        "of",
        "to",
        "from",
        "users",
        "user",
        "product",
        "percentage",
        "percent",
        "rating",
        "rated",
        "respective",
        "corresponds",
    }
    terms = set()
    for term in re.findall(r"[a-z0-9%]+", query.lower()):
        if len(term) <= 2 or term in stop_terms:
            continue
        terms.add(term)
    return terms


def _query_overlap_score(query: str, text: str, metadata: dict | None = None) -> float:
    metadata = metadata or {}
    terms = _extract_query_terms(query)
    haystack = _normalize_for_match(
        " ".join(
            filter(
                None,
                [
                    text,
                    metadata.get("source_file", ""),
                    metadata.get("section_title", ""),
                    metadata.get("caption_text", ""),
                    metadata.get("title", ""),
                ],
            )
        )
    )
    if not haystack:
        return 0.0

    score = 0.0
    for term in terms:
        if term in haystack:
            score += 1.0

    query_lower = query.lower()
    if "very good" in query_lower and "very good" in haystack:
        score += 1.5
        if "%" in haystack:
            score += 1.5
    if "good rating" in query_lower and "good" in haystack:
        score += 1.0
        if "%" in haystack:
            score += 1.5
    if "satisfaction" in query_lower and "satisfaction" in haystack:
        score += 1.25
    if "categories" in query_lower and haystack.count("%") >= 2:
        score += 1.0

    return score


def _extract_chart_value_pairs(text: str) -> list[tuple[str, str]]:
    pairs = []
    seen = set()

    def add_pair(label: str, value: str) -> None:
        clean_label = re.sub(r"\s+", " ", label).strip(" -:|")
        clean_label = re.sub(r"^\d+[\.\)]\s*", "", clean_label)
        clean_value = value.strip()
        if not clean_label or not clean_value:
            return
        key = (clean_label.lower(), clean_value)
        if key in seen:
            return
        seen.add(key)
        pairs.append((clean_label, clean_value))

    inline_patterns = (
        r"\b(very good|good|average|fair|poor|bad|very bad|excellent)\b\s*[:=-]?\s*(\d{1,3}%)",
        r"(\d{1,3}%)\s+(very good|good|average|fair|poor|bad|very bad|excellent)\b",
    )
    lowered = text.lower()
    for pattern in inline_patterns:
        for match in re.finditer(pattern, lowered, flags=re.IGNORECASE):
            first, second = match.groups()
            if first.endswith("%"):
                add_pair(label=second, value=first)
            else:
                add_pair(label=first, value=second)

    for line in text.splitlines():
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) < 2:
            continue
        if all(set(cell) <= {"-", " "} for cell in cells):
            continue

        percent_cells = [cell for cell in cells if re.fullmatch(r"\d{1,3}%", cell)]
        label_cells = [
            cell for cell in cells
            if cell
            and not re.fullmatch(r"\d{1,3}%?", cell)
            and not re.fullmatch(r"-+", cell)
            and len(cell.split()) <= 6
        ]
        if not percent_cells or not label_cells:
            continue

        preferred_labels = [
            cell for cell in label_cells if any(term in cell.lower() for term in CHART_RATING_TERMS)
        ]
        label = preferred_labels[-1] if preferred_labels else label_cells[0]
        add_pair(label=label, value=percent_cells[0])

    return pairs


def _extract_chart_summary(text: str) -> str:
    lowered = text.lower()
    if "%" not in text:
        return ""
    if not any(term in lowered for term in ("chart", "graph", "rating", "satisfaction", "very good", "good")):
        return ""

    pairs = _extract_chart_value_pairs(text)
    if not pairs:
        return ""

    title = ""
    for line in text.splitlines():
        stripped = line.strip().lstrip("#").strip()
        if not stripped:
            continue
        if "satisfaction" in stripped.lower() or "rating" in stripped.lower():
            title = stripped
            break

    parts = ["Structured chart summary (parser-derived; layout may be noisy)"]
    if title:
        parts.append(f"Title: {title}")

    parts.append("Detected label/value pairs:")
    for label, value in pairs:
        parts.append(f"- {label} = {value}")

    return "\n".join(parts)


class _ExpandedNode:
    def __init__(self, node_id: str, text: str, metadata: dict):
        self.node_id = node_id
        self._text = text
        self.metadata = metadata

    def get_content(self, metadata_mode=None):
        return self._text


def _make_expanded_candidate(node_id: str, text: str, metadata: dict, score: float):
    return SimpleNamespace(
        node=_ExpandedNode(node_id=node_id, text=text, metadata=metadata),
        score=score,
    )


def _load_storage_context(modules: dict, settings: RetrievalBackendSettings, vector_store):
    storage_dir = Path(settings.llamaindex_storage_dir)
    if storage_dir.exists():
        try:
            return modules["StorageContext"].from_defaults(
                persist_dir=settings.llamaindex_storage_dir,
                vector_store=vector_store,
            )
        except TypeError:
            pass
    return modules["StorageContext"].from_defaults(vector_store=vector_store)


def _load_llamaparse_documents(pdf_path: str | Path, settings: RetrievalBackendSettings, document_cls):
    if not settings.llamaindex_use_llamaparse or not settings.llama_parse_api_key:
        raise RuntimeError("LlamaParse is not configured.")
    if not is_llamaparse_available():
        raise RuntimeError("llama-parse is not installed.")

    llama_parse_module = import_module("llama_parse")
    parser_cls = getattr(llama_parse_module, "LlamaParse")

    parse_kwargs = {
        "api_key": settings.llama_parse_api_key,
        "result_type": settings.llama_parse_result_type,
        "language": settings.llama_parse_language,
        "verbose": settings.llama_parse_verbose,
    }
    if settings.llama_parse_parsing_instruction:
        parse_kwargs["parsing_instruction"] = settings.llama_parse_parsing_instruction
    if settings.llama_parse_split_by_page:
        parse_kwargs["split_by_page"] = True

    try:
        parser = parser_cls(**parse_kwargs)
    except TypeError:
        parse_kwargs.pop("split_by_page", None)
        parser = parser_cls(**parse_kwargs)

    parsed_documents = parser.load_data(str(pdf_path))
    if not parsed_documents:
        raise RuntimeError(f"LlamaParse returned no documents for {pdf_path}")

    source_file = str(pdf_path)
    file_stem = Path(source_file).stem.replace(" ", "_").lower()
    documents = []

    for index, parsed_document in enumerate(parsed_documents, start=1):
        text = getattr(parsed_document, "text", "") or ""
        if not text.strip():
            continue

        metadata = _normalize_metadata(dict(getattr(parsed_document, "metadata", {}) or {}))
        page_number = _extract_page_number(metadata, index)
        metadata.update({
            "source_file": source_file,
            "page_number": page_number,
            "page_number_start": page_number,
            "page_number_end": page_number,
            "parser_backend": "llamaparse",
            "chunk_type": _infer_chunk_type(text, metadata),
        })
        documents.append(
            _make_document(
                document_cls=document_cls,
                text=text,
                metadata=metadata,
                doc_id=f"{file_stem}__page__{page_number}",
            )
        )

        chart_summary = _extract_chart_summary(text)
        if chart_summary:
            summary_metadata = dict(metadata)
            summary_metadata.update({
                "chunk_type": "chart",
                "chart_summary": True,
                "title": metadata.get("title", "") or "Structured chart summary",
            })
            documents.append(
                _make_document(
                    document_cls=document_cls,
                    text=chart_summary,
                    metadata=summary_metadata,
                    doc_id=f"{file_stem}__page__{page_number}__chart_summary",
                )
            )

    if not documents:
        raise RuntimeError(f"LlamaParse returned only empty documents for {pdf_path}")

    return documents, "llamaparse"


def _load_legacy_documents(pdf_path: str | Path, document_cls):
    structured_document = load_pdf_document(pdf_path, parser_settings=get_parser_settings())
    chunks = build_document_chunks(structured_document, text_chunk_size=220, text_overlap=40, table_row_window=5)
    documents = []

    for chunk in chunks:
        metadata = _normalize_metadata(dict(chunk["metadata"]))
        metadata["source_file"] = structured_document["source_file"]
        metadata["parser_backend"] = "legacy"
        page_number = metadata.get("page_number") or metadata.get("page_number_start") or 1
        metadata["page_number"] = int(page_number)
        documents.append(
            _make_document(
                document_cls=document_cls,
                text=chunk["text"],
                metadata=metadata,
                doc_id=chunk["id"],
            )
        )

    return documents, "legacy"


def _annotate_nodes(nodes: list, parser_backend: str) -> None:
    for node in nodes:
        metadata = _normalize_metadata(dict(getattr(node, "metadata", {}) or {}))
        text = _node_text(node)
        metadata.setdefault("parser_backend", parser_backend)
        metadata.setdefault("chunk_type", _infer_chunk_type(text, metadata))
        metadata.setdefault("chunk_id", getattr(node, "node_id", metadata.get("chunk_id", "")))
        node.metadata = metadata


class LlamaIndexIngestor:
    def __init__(self, settings: RetrievalBackendSettings | None = None):
        self.settings = settings or get_retrieval_backend_settings()
        self.modules = _load_llamaindex_modules()

    def _load_documents(self, pdf_path: str | Path):
        document_cls = self.modules["Document"]
        if self.settings.llamaindex_use_llamaparse and self.settings.llama_parse_api_key:
            try:
                return _load_llamaparse_documents(pdf_path, self.settings, document_cls)
            except Exception:
                if not self.settings.llamaindex_fallback_to_legacy:
                    raise
        return _load_legacy_documents(pdf_path, document_cls)

    def ingest_pdf(self, pdf_path: str | Path) -> dict:
        chromadb = import_module("chromadb")

        documents, parser_backend = self._load_documents(pdf_path)
        hierarchical_parser = self.modules["HierarchicalNodeParser"].from_defaults(
            chunk_sizes=list(self.settings.llamaindex_chunk_sizes)
        )
        all_nodes = hierarchical_parser.get_nodes_from_documents(documents)
        leaf_nodes = self.modules["get_leaf_nodes"](all_nodes) or all_nodes
        _annotate_nodes(all_nodes, parser_backend)
        _annotate_nodes(leaf_nodes, parser_backend)

        chroma_client = chromadb.PersistentClient(path=self.settings.db_path)
        chroma_collection = chroma_client.get_or_create_collection(name=self.settings.collection_name)
        vector_store = self.modules["ChromaVectorStore"](chroma_collection=chroma_collection)
        storage_context = _load_storage_context(self.modules, self.settings, vector_store)

        if hasattr(storage_context, "docstore"):
            try:
                storage_context.docstore.add_documents(documents, allow_update=True)
                storage_context.docstore.add_documents(all_nodes, allow_update=True)
            except TypeError:
                storage_context.docstore.add_documents(documents)
                storage_context.docstore.add_documents(all_nodes)

        embed_model = self.modules["HuggingFaceEmbedding"](model_name=self.settings.embedding_model_name)
        self.modules["VectorStoreIndex"](leaf_nodes, storage_context=storage_context, embed_model=embed_model)

        try:
            storage_context.persist(persist_dir=self.settings.llamaindex_storage_dir)
        except TypeError:
            storage_context.persist(self.settings.llamaindex_storage_dir)

        return {
            "parser_backend": parser_backend,
            "source_documents": len(documents),
            "nodes_created": len(all_nodes),
            "leaf_nodes": len(leaf_nodes),
        }


class LlamaIndexRetriever:
    def __init__(self, settings: RetrievalBackendSettings | None = None):
        self.settings = settings or get_retrieval_backend_settings()
        self.modules = _load_llamaindex_modules()
        self._embed_model = self.modules["HuggingFaceEmbedding"](model_name=self.settings.embedding_model_name)

    def _load_index(self):
        chromadb = import_module("chromadb")
        chroma_client = chromadb.PersistentClient(path=self.settings.db_path)
        chroma_collection = chroma_client.get_or_create_collection(name=self.settings.collection_name)
        vector_store = self.modules["ChromaVectorStore"](chroma_collection=chroma_collection)
        storage_context = _load_storage_context(self.modules, self.settings, vector_store)

        index = self.modules["VectorStoreIndex"].from_vector_store(
            vector_store=vector_store,
            storage_context=storage_context,
            embed_model=self._embed_model,
        )
        return index, storage_context, chroma_collection

    def _expand_same_page_context(self, query: str, candidates: list, chroma_collection, max_seeds: int = 3, max_siblings_per_seed: int = 2) -> list:
        expanded = list(candidates)
        seen_ids = {getattr(item.node, "node_id", "") for item in expanded}

        seed_candidates = sorted(
            candidates,
            key=lambda item: (
                -_query_overlap_score(
                    query,
                    _node_text(item.node),
                    getattr(item.node, "metadata", {}) or {},
                ),
                -float(item.score or 0.0),
            ),
        )

        for seed in seed_candidates[:max_seeds]:
            metadata = getattr(seed.node, "metadata", {}) or {}
            source_file = metadata.get("source_file")
            page_number = metadata.get("page_number")
            if not source_file or page_number is None:
                continue

            rows = chroma_collection.get(
                where={"$and": [{"source_file": source_file}, {"page_number": page_number}]},
                include=["documents", "metadatas"],
            )

            sibling_count = 0
            for row_id, row_doc, row_meta in zip(rows.get("ids", []), rows.get("documents", []), rows.get("metadatas", [])):
                if row_id in seen_ids:
                    continue
                sibling_meta = _normalize_metadata(dict(row_meta or {}))
                sibling_meta["retrieval_expansion"] = "same_page"
                sibling_meta["retrieval_seed_id"] = getattr(seed.node, "node_id", "")
                expanded.append(
                    _make_expanded_candidate(
                        node_id=row_id,
                        text=row_doc,
                        metadata=sibling_meta,
                        score=max(0.0, float(seed.score or 0.0) - 0.015 - (0.01 * sibling_count)),
                    )
                )
                seen_ids.add(row_id)
                sibling_count += 1
                if sibling_count >= max_siblings_per_seed:
                    break

        return expanded

    def _rerank_nodes(self, query: str, candidates: list, top_k: int) -> list:
        query_lower = query.lower()
        wants_visual = any(term in query_lower for term in VISUAL_TERMS)
        wants_table = any(term in query_lower for term in TABLE_TERMS)

        source_counts = Counter(
            (getattr(item.node, "metadata", {}) or {}).get("source_file", "")
            for item in candidates
        )
        source_support = Counter()
        page_support = Counter()
        overlap_scores = {}

        for item in candidates:
            node = item.node
            metadata = getattr(node, "metadata", {}) or {}
            overlap = _query_overlap_score(query, _node_text(node), metadata)
            node_id = getattr(node, "node_id", "")
            overlap_scores[node_id] = overlap
            if overlap <= 0:
                continue
            source_file = metadata.get("source_file", "")
            page_number = metadata.get("page_number")
            if source_file:
                source_support[source_file] += 1
            if source_file and page_number is not None:
                page_support[(source_file, page_number)] += 1

        reranked = []
        for index, item in enumerate(candidates):
            node = item.node
            metadata = getattr(node, "metadata", {}) or {}
            text_lower = _node_text(node).lower()
            score = float(item.score or 0.0)
            chunk_type = metadata.get("chunk_type", "")
            source_file = metadata.get("source_file", "")
            page_number = metadata.get("page_number")
            overlap = overlap_scores.get(getattr(node, "node_id", ""), 0.0)
            visual_signal_in_text = "%" in text_lower or any(
                term in text_lower for term in ("satisfaction", "very good", "good", "chart", "graph", "figure", "pie")
            )

            if wants_visual:
                if chunk_type in {"chart", "figure"} and (overlap > 0 or visual_signal_in_text):
                    score += 0.05
                elif chunk_type in {"image", "ocr_text"} and (overlap > 0 or visual_signal_in_text):
                    score += 0.02
                if metadata.get("parser_backend") == "llamaparse":
                    score += 0.03
                if metadata.get("caption_text"):
                    score += 0.03

            if wants_table:
                if chunk_type in {"table", "table_rows"}:
                    score += 0.06
                elif chunk_type == "table_parent":
                    score += 0.04

            if overlap > 0:
                score += min(0.14, overlap * 0.035)

            if any(term in query_lower for term in ("satisfaction", "very good", "good rating", "highest percentage")):
                if "%" in text_lower and any(term in text_lower for term in CHART_RATING_TERMS):
                    score += 0.08
            if "very good" in query_lower and "very good" in text_lower and "%" in text_lower:
                score += 0.08
            if "good rating" in query_lower and "good" in text_lower and "%" in text_lower:
                score += 0.08
            if "pie chart" in query_lower and "%" in text_lower and any(term in text_lower for term in CHART_RATING_TERMS):
                score += 0.06

            if source_file and source_counts[source_file] > 1:
                score += 0.01 * min(source_counts[source_file] - 1, 2)
            if source_file and source_support[source_file] > 1:
                score += 0.03 * min(source_support[source_file] - 1, 3)
            if source_file and page_number is not None and page_support[(source_file, page_number)] > 1:
                score += 0.035 * min(page_support[(source_file, page_number)] - 1, 2)
            if metadata.get("retrieval_expansion") == "same_page":
                score += 0.02

            reranked.append((score, index, item))

        reranked.sort(key=lambda row: (-row[0], row[1]))
        return [row[2] for row in reranked[:top_k]]

    def retrieve(self, query: str, top_k: int = 3) -> dict:
        index, storage_context, chroma_collection = self._load_index()
        search_k = max(top_k * 4, self.settings.llamaindex_similarity_top_k)
        base_retriever = index.as_retriever(similarity_top_k=search_k)
        warnings = []

        candidates = list(base_retriever.retrieve(query))
        try:
            auto_retriever = self.modules["AutoMergingRetriever"](base_retriever, storage_context, verbose=False)
            merged_candidates = list(auto_retriever.retrieve(query))
        except Exception as exc:
            warnings.append(f"AutoMergingRetriever failed: {type(exc).__name__}: {exc}")
            merged_candidates = []

        deduped = {}
        for item in merged_candidates + candidates:
            node = item.node
            node_id = getattr(node, "node_id", "")
            if node_id and node_id not in deduped:
                deduped[node_id] = item

        expanded_candidates = self._expand_same_page_context(
            query=query,
            candidates=list(deduped.values()),
            chroma_collection=chroma_collection,
        )
        deduped = {}
        for item in expanded_candidates:
            node_id = getattr(item.node, "node_id", "")
            if node_id and node_id not in deduped:
                deduped[node_id] = item

        final_candidates = self._rerank_nodes(query, list(deduped.values()), top_k=top_k)

        ids = []
        documents = []
        metadatas = []
        distances = []

        for item in final_candidates:
            node = item.node
            metadata = _normalize_metadata(dict(getattr(node, "metadata", {}) or {}))
            metadata.setdefault("chunk_id", getattr(node, "node_id", metadata.get("chunk_id", "")))
            metadata.setdefault("retrieval_backend", "llamaindex")
            if warnings:
                metadata.setdefault("retrieval_warning", " | ".join(warnings))
            ids.append(getattr(node, "node_id", metadata.get("chunk_id", "")))
            documents.append(_node_text(node))
            metadatas.append(metadata)
            distances.append(_score_to_distance(item.score))

        return {
            "query": query,
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
            "distances": distances,
            "backend": "llamaindex",
            "warnings": warnings,
        }
