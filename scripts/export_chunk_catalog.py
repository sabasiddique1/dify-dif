from pathlib import Path
import json

from app.vector_store import VectorStore


def main():
    store = VectorStore(path="data/vectordb", collection_name="rag_chunks")

    data = store.collection.get(include=["documents", "metadatas"])

    ids = data.get("ids", [])
    documents = data.get("documents", [])
    metadatas = data.get("metadatas", [])

    output = []

    for doc_id, doc, meta in zip(ids, documents, metadatas):
        output.append({
            "id": doc_id,
            "chunk_type": meta.get("chunk_type"),
            "source_file": meta.get("source_file"),
            "page_number": meta.get("page_number"),
            "section_title": meta.get("section_title"),
            "ocr_source": meta.get("ocr_source"),
            "ocr_engine": meta.get("ocr_engine"),
            "chunk_index": meta.get("chunk_index"),
            "text_preview": doc[:300] if doc else ""
        })

    output_path = Path("data/chunk_catalog.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Exported {len(output)} chunks to {output_path}")


if __name__ == "__main__":
    main()
