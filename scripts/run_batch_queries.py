import sys

from app.rag_pipeline import RAGPipeline
from app.query_loader import load_queries

query_file = sys.argv[1] if len(sys.argv) > 1 else "Questions.txt"
queries = load_queries(query_file)

pipeline = RAGPipeline()
results = pipeline.ask_many(queries=queries, top_k=3)

for result in results:
    print("\n" + "=" * 60)
    print("QUERY:")
    print(result["query"])

    print("\nSOURCE FILES:")
    for meta in result["metadatas"]:
        print("-", meta["source_file"])

    print("\nFINAL ANSWER:")
    print(result["answer"])
    print("=" * 60)
