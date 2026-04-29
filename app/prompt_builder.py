def build_prompt(query: str, documents: list[str], metadatas: list[dict] | None = None) -> str:
    entries = []

    for index, document in enumerate(documents, start=1):
        metadata = metadatas[index - 1] if metadatas and index - 1 < len(metadatas) else {}
        entries.append({
            "index": index,
            "document": document,
            "metadata": metadata,
            "source_file": metadata.get("source_file", ""),
        })

    source_stats = {}
    for entry in entries:
        source = entry["source_file"]
        stats = source_stats.setdefault(source, {"count": 0, "first_index": entry["index"], "support": 0.0})
        stats["count"] += 1
        stats["first_index"] = min(stats["first_index"], entry["index"])
        stats["support"] += 1.0 / entry["index"]

    entries.sort(
        key=lambda entry: (
            source_stats[entry["source_file"]]["first_index"],
            -source_stats[entry["source_file"]]["support"],
            -source_stats[entry["source_file"]]["count"],
            entry["metadata"].get("page_number", 10**9),
            entry["index"],
        )
    )

    context_blocks = []
    for entry in entries:
        metadata = entry["metadata"]
        labels = [f"Chunk {entry['index']}"]

        if metadata.get("chunk_type"):
            labels.append(f"type={metadata['chunk_type']}")
        if metadata.get("page_number"):
            labels.append(f"page={metadata['page_number']}")
        if metadata.get("section_title"):
            labels.append(f"section={metadata['section_title']}")
        if metadata.get("source_file"):
            labels.append(f"source={metadata['source_file']}")
        if metadata.get("parser_backend"):
            labels.append(f"parser={metadata['parser_backend']}")
        if metadata.get("retrieval_backend"):
            labels.append(f"retrieval={metadata['retrieval_backend']}")
        if metadata.get("retrieval_expansion"):
            labels.append(f"expand={metadata['retrieval_expansion']}")
        if metadata.get("ocr_source"):
            labels.append(f"ocr={metadata['ocr_source']}")
        if metadata.get("ocr_engine"):
            labels.append(f"ocr_engine={metadata['ocr_engine']}")

        context_blocks.append(f"[{' | '.join(labels)}]\n{entry['document']}")

    context = "\n\n".join(context_blocks)

    prompt = f"""
You are a helpful assistant.
Answer the user's question using only the provided context.
If the answer is not in the context, say: "I could not find that in the provided documents."

Context:
{context}

Question:
{query}

Answer:
""".strip()

    return prompt
