from pathlib import Path


def load_queries(path: str | Path = "Questions.txt") -> list[str]:
    query_file = Path(path)

    if not query_file.exists():
        raise FileNotFoundError(f"Query file not found: {query_file}")

    queries = []

    for line in query_file.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip().strip('"').strip("'")
        if not cleaned or cleaned.startswith("#"):
            continue
        if cleaned:
            queries.append(cleaned)

    if not queries:
        raise ValueError(f"No queries found in {query_file}")

    return queries
