import sys

from app.retriever import Retriever
from app.query_loader import load_queries

query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else load_queries()[0]

retriever = Retriever()
results = retriever.retrieve(query=query, top_k=3)

print("\nQUERY:")
print(results["query"])
print("BACKEND:", results.get("backend"))

print("\nTOP RETRIEVED CHUNKS:\n")
for i, (doc, chunk_id, meta) in enumerate(zip(results["documents"], results["ids"], results["metadatas"])):
    print(f"--- Chunk {i+1} ---")
    print("ID:", chunk_id)
    print("TYPE:", meta.get("chunk_type"))
    print("PARSER BACKEND:", meta.get("parser_backend"))
    print("RETRIEVAL BACKEND:", meta.get("retrieval_backend"))
    print("PAGE:", meta.get("page_number"))
    print("SECTION:", meta.get("section_title"))
    print("OCR SOURCE:", meta.get("ocr_source"))
    print("OCR ENGINE:", meta.get("ocr_engine"))
    print(doc[:1200] + ("\n...[truncated]" if len(doc) > 1200 else ""))
    print()

print("\nMETADATA:\n")
for i, meta in enumerate(results["metadatas"]):
    print(f"--- Metadata {i+1} ---")
    print(meta)
    print()

print("\nDISTANCES:\n")
for i, dist in enumerate(results["distances"]):
    print(f"Chunk {i+1} distance: {dist}")
