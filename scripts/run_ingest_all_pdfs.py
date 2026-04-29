from app.chunker import build_document_chunks
from app.config import get_pdf_files, get_retrieval_backend_settings
from app.document_parser import load_pdf_document
from app.embedder import Embedder
from app.llamaindex_backend import LlamaIndexIngestor, is_llamaindex_available
from app.vector_store import VectorStore


def _ingest_with_legacy_backend(pdf_files: list[str], backend_settings) -> None:
    embedder = Embedder(model_name=backend_settings.embedding_model_name)
    store = VectorStore(path=backend_settings.db_path, collection_name=backend_settings.collection_name)
    total_chunks = 0

    print(f"Found {len(pdf_files)} PDF(s) to ingest.\n")

    for pdf_path in pdf_files:
        print(f"Ingesting: {pdf_path}")

        document = load_pdf_document(pdf_path)
        print("  Loaded pages:", len(document["pages"]))

        chunks = build_document_chunks(document, text_chunk_size=220, text_overlap=40, table_row_window=5)
        print("  Chunks created:", len(chunks))

        documents = [chunk["text"] for chunk in chunks]
        ids = [chunk["id"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]

        vectors = embedder.embed(documents)
        print("  Embeddings created:", len(vectors))

        store.add(
            ids=ids,
            documents=documents,
            embeddings=vectors.tolist(),
            metadatas=metadatas,
        )

        total_chunks += len(chunks)
        print("  Stored successfully.\n")

    print("All files ingested.")
    print("Total chunks stored:", total_chunks)
    print("Total vectors in DB:", store.count())


def _ingest_with_llamaindex_backend(pdf_files: list[str], backend_settings) -> None:
    ingestor = LlamaIndexIngestor(settings=backend_settings)
    total_leaf_nodes = 0

    print(f"Found {len(pdf_files)} PDF(s) to ingest.\n")

    for pdf_path in pdf_files:
        print(f"Ingesting: {pdf_path}")
        stats = ingestor.ingest_pdf(pdf_path)
        total_leaf_nodes += stats["leaf_nodes"]
        print("  Parser backend:", stats["parser_backend"])
        print("  Source documents:", stats["source_documents"])
        print("  Nodes created:", stats["nodes_created"])
        print("  Leaf nodes stored:", stats["leaf_nodes"])
        print("  Stored successfully.\n")

    store = VectorStore(path=backend_settings.db_path, collection_name=backend_settings.collection_name)
    print("All files ingested.")
    print("Total leaf nodes stored:", total_leaf_nodes)
    print("Total vectors in DB:", store.count())


def main():
    pdf_files = get_pdf_files(use_manual_list=False)
    backend_settings = get_retrieval_backend_settings()

    if backend_settings.backend == "llamaindex":
        if is_llamaindex_available():
            _ingest_with_llamaindex_backend(pdf_files, backend_settings)
            return
        if backend_settings.llamaindex_fallback_to_legacy:
            print("LlamaIndex dependencies are unavailable. Falling back to legacy ingestion.\n")
        else:
            raise RuntimeError(
                "RAG_RETRIEVAL_BACKEND=llamaindex is configured, but LlamaIndex dependencies are not installed."
            )

    _ingest_with_legacy_backend(pdf_files, backend_settings)


if __name__ == "__main__":
    main()
