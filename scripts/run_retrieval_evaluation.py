import json
from pathlib import Path

from app.retriever import Retriever
from app.evaluator import precision_at_k, recall_at_k, f1_at_k, ndcg_at_k

EVAL_FILE = Path("data/eval_queries.json")
TOP_K = 3


def main():
    with EVAL_FILE.open("r", encoding="utf-8") as f:
        eval_data = json.load(f)

    retriever = Retriever()

    precision_scores = []
    recall_scores = []
    f1_scores = []
    ndcg_scores = []

    for item in eval_data:
        query = item["query"]
        relevant_ids = item["relevant_ids"]

        results = retriever.retrieve(query=query, top_k=TOP_K)
        retrieved_ids = results["ids"]

        p = precision_at_k(retrieved_ids, relevant_ids, TOP_K)
        r = recall_at_k(retrieved_ids, relevant_ids, TOP_K)
        f1 = f1_at_k(retrieved_ids, relevant_ids, TOP_K)
        ndcg = ndcg_at_k(retrieved_ids, relevant_ids, TOP_K)

        precision_scores.append(p)
        recall_scores.append(r)
        f1_scores.append(f1)
        ndcg_scores.append(ndcg)

        print("\n" + "=" * 70)
        print("QUERY:", query)
        print("RELEVANT IDS:", relevant_ids)
        print("RETRIEVED IDS:", retrieved_ids)
        print(f"Precision@{TOP_K}: {p:.3f}")
        print(f"Recall@{TOP_K}: {r:.3f}")
        print(f"F1@{TOP_K}: {f1:.3f}")
        print(f"nDCG@{TOP_K}: {ndcg:.3f}")

    print("\n" + "#" * 70)
    print("AVERAGE SCORES")
    print(f"Mean Precision@{TOP_K}: {sum(precision_scores)/len(precision_scores):.3f}")
    print(f"Mean Recall@{TOP_K}: {sum(recall_scores)/len(recall_scores):.3f}")
    print(f"Mean F1@{TOP_K}: {sum(f1_scores)/len(f1_scores):.3f}")
    print(f"Mean nDCG@{TOP_K}: {sum(ndcg_scores)/len(ndcg_scores):.3f}")


if __name__ == "__main__":
    main()