import json
from pathlib import Path

from app.evaluator import source_hit_at_k, term_hit_in_context
from app.retriever import Retriever

BENCHMARK_FILE = Path("data/eval_visual_queries.json")
TOP_K = 5


def main():
    with BENCHMARK_FILE.open("r", encoding="utf-8") as handle:
        benchmark_data = json.load(handle)

    retriever = Retriever()
    source_scores = []
    term_scores = []

    for item in benchmark_data:
        query = item["query"]
        expected_sources = item.get("expected_sources", [])
        expected_terms = item.get("expected_terms_any", [])

        results = retriever.retrieve(query=query, top_k=TOP_K)
        source_score = source_hit_at_k(results["metadatas"], expected_sources, TOP_K)
        term_score = term_hit_in_context(results["documents"], expected_terms)
        source_scores.append(source_score)
        term_scores.append(term_score)

        print("\n" + "=" * 80)
        print("QUERY:", query)
        print("BACKEND:", results.get("backend"))
        print("EXPECTED SOURCES:", expected_sources)
        print("EXPECTED TERMS:", expected_terms)
        print(f"SOURCE-HIT@{TOP_K}: {source_score:.0f}")
        print(f"TERM-HIT: {term_score:.0f}")

        for index, (chunk_id, document, metadata, distance) in enumerate(
            zip(results["ids"], results["documents"], results["metadatas"], results["distances"]),
            start=1,
        ):
            print(f"\n--- RETRIEVED CHUNK {index} ---")
            print("ID:", chunk_id)
            print("TYPE:", metadata.get("chunk_type"))
            print("PARSER BACKEND:", metadata.get("parser_backend"))
            print("SOURCE FILE:", metadata.get("source_file"))
            print("PAGE:", metadata.get("page_number"))
            print("DISTANCE:", distance)
            print(document[:1200] + ("\n...[truncated]" if len(document) > 1200 else ""))

    print("\n" + "#" * 80)
    print("VISUAL BENCHMARK SUMMARY")
    print(f"Mean SOURCE-HIT@{TOP_K}: {sum(source_scores)/len(source_scores):.3f}")
    print(f"Mean TERM-HIT: {sum(term_scores)/len(term_scores):.3f}")


if __name__ == "__main__":
    main()
