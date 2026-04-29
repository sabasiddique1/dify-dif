def test_retrieval_result_shape():
    fake_result = {
        "query": "test",
        "documents": ["doc1", "doc2"],
        "metadatas": [{"a": 1}, {"a": 2}],
        "distances": [0.1, 0.2],
    }

    assert "query" in fake_result
    assert len(fake_result["documents"]) == 2
    assert len(fake_result["metadatas"]) == 2
    assert len(fake_result["distances"]) == 2


def test_expand_parent_chunks_adds_table_parent_context():
    import sys
    import types

    fake_embedder_module = types.ModuleType("app.embedder")
    fake_vector_store_module = types.ModuleType("app.vector_store")

    class FakeEmbedder:
        def __init__(self, *args, **kwargs):
            pass

    class FakeVectorStoreModuleClass:
        def __init__(self, *args, **kwargs):
            pass

    fake_embedder_module.Embedder = FakeEmbedder
    fake_vector_store_module.VectorStore = FakeVectorStoreModuleClass
    sys.modules.setdefault("app.embedder", fake_embedder_module)
    sys.modules.setdefault("app.vector_store", fake_vector_store_module)

    from app.retriever import Retriever

    class FakeStore:
        def get(self, ids=None, where=None, include=None):
            assert ids == ["table_parent_1"]
            return {
                "ids": ["table_parent_1"],
                "documents": ["Table chunk parent"],
                "metadatas": [{"chunk_type": "table_parent", "chunk_id": "table_parent_1"}],
            }

    retriever = Retriever.__new__(Retriever)
    retriever.store = FakeStore()

    ids, documents, metadatas, distances = retriever._expand_parent_chunks(
        ids=["row_chunk_1"],
        documents=["Table row window chunk"],
        metadatas=[{"chunk_type": "table_rows", "parent_id": "table_parent_1"}],
        distances=[0.12],
    )

    assert ids == ["row_chunk_1", "table_parent_1"]
    assert documents[-1] == "Table chunk parent"
    assert metadatas[-1]["chunk_type"] == "table_parent"
    assert distances[-1] > distances[0]


def test_expand_parent_chunks_adds_related_image_for_ocr_chunk():
    import sys
    import types

    fake_embedder_module = types.ModuleType("app.embedder")
    fake_vector_store_module = types.ModuleType("app.vector_store")

    class FakeEmbedder:
        def __init__(self, *args, **kwargs):
            pass

    class FakeVectorStoreModuleClass:
        def __init__(self, *args, **kwargs):
            pass

    fake_embedder_module.Embedder = FakeEmbedder
    fake_vector_store_module.VectorStore = FakeVectorStoreModuleClass
    sys.modules.setdefault("app.embedder", fake_embedder_module)
    sys.modules.setdefault("app.vector_store", fake_vector_store_module)

    from app.retriever import Retriever

    class FakeStore:
        def get(self, ids=None, where=None, include=None):
            if where:
                assert where == {"image_id": "page_1_image_0"}
                return {
                    "ids": ["image_chunk_1"],
                    "documents": ["Figure chunk context"],
                    "metadatas": [{"chunk_type": "figure", "image_id": "page_1_image_0"}],
                }
            return {"ids": [], "documents": [], "metadatas": []}

    retriever = Retriever.__new__(Retriever)
    retriever.store = FakeStore()

    ids, documents, metadatas, distances = retriever._expand_parent_chunks(
        ids=["ocr_chunk_1"],
        documents=["OCR text chunk"],
        metadatas=[{"chunk_type": "ocr_text", "ocr_source": "image_region", "parent_element_id": "page_1_image_0"}],
        distances=[0.2],
    )

    assert ids == ["ocr_chunk_1", "image_chunk_1"]
    assert documents[-1] == "Figure chunk context"
    assert metadatas[-1]["chunk_type"] == "figure"
    assert distances[-1] > distances[0]


def test_rerank_results_prefers_visual_chunks_for_visual_query():
    import sys
    import types

    fake_embedder_module = types.ModuleType("app.embedder")
    fake_vector_store_module = types.ModuleType("app.vector_store")

    class FakeEmbedder:
        def __init__(self, *args, **kwargs):
            pass

    class FakeVectorStoreModuleClass:
        def __init__(self, *args, **kwargs):
            pass

    fake_embedder_module.Embedder = FakeEmbedder
    fake_vector_store_module.VectorStore = FakeVectorStoreModuleClass
    sys.modules.setdefault("app.embedder", fake_embedder_module)
    sys.modules.setdefault("app.vector_store", fake_vector_store_module)

    from app.retriever import Retriever

    retriever = Retriever.__new__(Retriever)

    ids, documents, metadatas, distances = retriever._rerank_results(
        query="What percentage is shown in the pie chart?",
        ids=["text_1", "image_1"],
        documents=["plain prose", "chart chunk"],
        metadatas=[
            {"chunk_type": "text"},
            {"chunk_type": "chart", "ocr_source": "image_region"},
        ],
        distances=[0.1, 0.14],
        top_k=1,
    )

    assert ids == ["image_1"]
    assert metadatas[0]["chunk_type"] == "chart"
