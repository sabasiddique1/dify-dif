import math


def precision_at_k(retrieved_ids, relevant_ids, k):
    retrieved_k = retrieved_ids[:k]
    if not retrieved_k:
        return 0.0
    relevant_retrieved = sum(1 for doc_id in retrieved_k if doc_id in relevant_ids)
    return relevant_retrieved / len(retrieved_k)


def recall_at_k(retrieved_ids, relevant_ids, k):
    if not relevant_ids:
        return 0.0
    retrieved_k = retrieved_ids[:k]
    relevant_retrieved = sum(1 for doc_id in retrieved_k if doc_id in relevant_ids)
    return relevant_retrieved / len(relevant_ids)


def f1_at_k(retrieved_ids, relevant_ids, k):
    p = precision_at_k(retrieved_ids, relevant_ids, k)
    r = recall_at_k(retrieved_ids, relevant_ids, k)
    if p + r == 0:
        return 0.0
    return 2 * (p * r) / (p + r)


def dcg_at_k(retrieved_ids, relevant_ids, k):
    retrieved_k = retrieved_ids[:k]
    score = 0.0
    for i, doc_id in enumerate(retrieved_k, start=1):
        rel = 1 if doc_id in relevant_ids else 0
        score += rel / math.log2(i + 1)
    return score


def idcg_at_k(relevant_ids, k):
    ideal_count = min(len(relevant_ids), k)
    score = 0.0
    for i in range(1, ideal_count + 1):
        score += 1 / math.log2(i + 1)
    return score


def ndcg_at_k(retrieved_ids, relevant_ids, k):
    ideal = idcg_at_k(relevant_ids, k)
    if ideal == 0:
        return 0.0
    return dcg_at_k(retrieved_ids, relevant_ids, k) / ideal


def source_hit_at_k(retrieved_metadatas, expected_sources, k):
    expected = set(expected_sources or [])
    if not expected:
        return 0.0

    for metadata in retrieved_metadatas[:k]:
        if metadata.get("source_file") in expected:
            return 1.0
    return 0.0


def term_hit_in_context(retrieved_documents, expected_terms):
    if not expected_terms:
        return 0.0

    context = "\n".join(retrieved_documents).lower()
    return 1.0 if any(term.lower() in context for term in expected_terms) else 0.0
