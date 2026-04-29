from app.config import get_retrieval_backend_settings
from app.embedder import Embedder
from app.llamaindex_backend import LlamaIndexRetriever, is_llamaindex_available
from app.vector_store import VectorStore


class Retriever:
    def __init__(self, model_name=None, db_path=None, collection_name=None):
        self.settings = get_retrieval_backend_settings()
        self.backend = "legacy"
        self._llama_retriever = None

        if self.settings.backend == "llamaindex":
            if is_llamaindex_available():
                self._llama_retriever = LlamaIndexRetriever(settings=self.settings)
                self.backend = "llamaindex"
                return
            if not self.settings.llamaindex_fallback_to_legacy:
                raise RuntimeError(
                    "RAG_RETRIEVAL_BACKEND=llamaindex is configured, but LlamaIndex dependencies are not installed."
                )

        self.embedder = Embedder(model_name=model_name or self.settings.embedding_model_name)
        self.store = VectorStore(
            path=db_path or self.settings.db_path,
            collection_name=collection_name or self.settings.collection_name,
        )

    def _expand_parent_chunks(self, ids, documents, metadatas, distances):
        parent_ids = []
        related_image_element_ids = []

        for metadata in metadatas:
            parent_id = metadata.get("parent_id")
            if (
                metadata.get("chunk_type") == "table_rows"
                and parent_id
                and parent_id not in ids
                and parent_id not in parent_ids
            ):
                parent_ids.append(parent_id)

            parent_element_id = metadata.get("parent_element_id")
            if (
                metadata.get("chunk_type") == "ocr_text"
                and metadata.get("ocr_source") == "image_region"
                and parent_element_id
                and parent_element_id not in related_image_element_ids
            ):
                related_image_element_ids.append(parent_element_id)

        fallback_distance = max(distances) + 0.001 if distances else 0.0

        if parent_ids:
            parent_rows = self.store.get(ids=parent_ids, include=["documents", "metadatas"])
            parent_documents = parent_rows.get("documents", [])
            parent_metadatas = parent_rows.get("metadatas", [])
            parent_ids_returned = parent_rows.get("ids", [])

            for parent_id, parent_document, parent_metadata in zip(parent_ids_returned, parent_documents, parent_metadatas):
                ids.append(parent_id)
                documents.append(parent_document)
                metadatas.append(parent_metadata)
                distances.append(fallback_distance)

        for image_element_id in related_image_element_ids:
            image_rows = self.store.get(
                where={"image_id": image_element_id},
                include=["documents", "metadatas"],
            )
            image_ids = image_rows.get("ids", [])
            image_documents = image_rows.get("documents", [])
            image_metadatas = image_rows.get("metadatas", [])

            for image_id, image_document, image_metadata in zip(image_ids, image_documents, image_metadatas):
                if image_id in ids:
                    continue
                ids.append(image_id)
                documents.append(image_document)
                metadatas.append(image_metadata)
                distances.append(fallback_distance)

        return ids, documents, metadatas, distances

    def _rerank_results(self, query, ids, documents, metadatas, distances, top_k):
        query_lower = query.lower()
        visual_terms = ("figure", "fig.", "chart", "graph", "diagram", "image", "caption", "percent", "%", "pie", "bar")
        table_terms = ("table", "row", "column", "header", "value", "entries")
        wants_visual = any(term in query_lower for term in visual_terms)
        wants_table = any(term in query_lower for term in table_terms)

        reranked = []
        for index, (chunk_id, document, metadata, distance) in enumerate(zip(ids, documents, metadatas, distances)):
            score = -float(distance)
            chunk_type = metadata.get("chunk_type", "")

            if wants_visual:
                if chunk_type in {"chart", "figure"}:
                    score += 0.12
                elif chunk_type in {"image", "ocr_text"}:
                    score += 0.07

                if metadata.get("ocr_source") == "image_region":
                    score += 0.08
                if metadata.get("caption_text"):
                    score += 0.03

            if wants_table:
                if chunk_type == "table_rows":
                    score += 0.12
                elif chunk_type == "table_parent":
                    score += 0.08

            reranked.append((score, index, chunk_id, document, metadata, distance))

        reranked.sort(key=lambda item: (-item[0], item[1]))
        reranked = reranked[:top_k]

        return (
            [item[2] for item in reranked],
            [item[3] for item in reranked],
            [item[4] for item in reranked],
            [item[5] for item in reranked],
        )

    def retrieve(self, query: str, top_k: int = 3):
        if self._llama_retriever is not None:
            return self._llama_retriever.retrieve(query=query, top_k=top_k)

        query_vector = self.embedder.embed([query])[0]
        search_k = max(top_k * 4, top_k)

        results = self.store.query(
            query_embeddings=[query_vector.tolist()],
            n_results=search_k
        )

        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        ids, documents, metadatas, distances = self._rerank_results(
            query=query,
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            distances=distances,
            top_k=top_k,
        )

        ids, documents, metadatas, distances = self._expand_parent_chunks(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            distances=distances,
        )

        return {
            "query": query,
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
            "distances": distances,
            "backend": self.backend,
        }
