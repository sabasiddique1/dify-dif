import sys

from app.rag_pipeline import RAGPipeline
from app.query_loader import load_queries

query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else load_queries()[0]

pipeline = RAGPipeline()
result = pipeline.ask(query=query, top_k=3)

print("\nQUERY:\n")
print(result["query"])
print("BACKEND:", result.get("backend"))

print("\nRETRIEVED CHUNKS:\n")
for i, (doc, chunk_id, meta) in enumerate(zip(result["documents"], result["ids"], result["metadatas"])):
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

print("\nSOURCE FILES:\n")
for meta in result["metadatas"]:
    print(meta["source_file"])

print("\nPROMPT PREVIEW:\n")
print(result["prompt"][:1500])

print("\nFINAL ANSWER:\n")
print(result["answer"])
