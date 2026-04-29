from app.retriever import Retriever
from app.prompt_builder import build_prompt
from app.generator import Generator


class RAGPipeline:
    def __init__(self):
        self.retriever = Retriever()
        self.generator = Generator()

    def ask(self, query: str, top_k: int = 3) -> dict:
        results = self.retriever.retrieve(query=query, top_k=top_k)
        prompt = build_prompt(
            query=query,
            documents=results["documents"],
            metadatas=results["metadatas"],
        )
        answer = self.generator.generate(prompt)

        return {
            "query": query,
            "ids": results["ids"],
            "documents": results["documents"],
            "metadatas": results["metadatas"],
            "distances": results["distances"],
            "backend": results.get("backend"),
            "prompt": prompt,
            "answer": answer,
        }

    def ask_many(self, queries: list[str], top_k: int = 3) -> list[dict]:
        outputs = []
        for query in queries:
            outputs.append(self.ask(query=query, top_k=top_k))
        return outputs
