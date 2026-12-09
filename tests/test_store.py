from types import SimpleNamespace

from app import config
from app.rag import REFUSAL, RAGService
from app.store import FaissStore


def make_chunk(chunk_id: str, text: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "document_id": "doc-1",
        "document_name": "guide.md",
        "section": "测试章节",
        "text": text,
    }


def test_faiss_store_searches_and_reloads(tmp_path):
    storage_dir = tmp_path / "中文索引"
    store = FaissStore(storage_dir)
    store.add(
        [make_chunk("1", "第一条"), make_chunk("2", "第二条")],
        [[1.0, 0.0], [0.0, 1.0]],
    )

    results = store.search([1.0, 0.0], top_k=1, min_score=0.1)
    reloaded = FaissStore(storage_dir)

    assert results[0]["text"] == "第一条"
    assert results[0]["score"] > 0.99
    assert reloaded.index.ntotal == 2
    assert reloaded.list_documents()[0]["chunk_count"] == 2


def test_low_score_results_are_filtered(tmp_path):
    store = FaissStore(tmp_path)
    store.add([make_chunk("1", "第一条")], [[1.0, 0.0]])

    assert store.search([0.0, 1.0], min_score=0.25) == []


def test_empty_retrieval_returns_refusal_without_llm(tmp_path):
    service = RAGService(FaissStore(tmp_path))
    service.retrieve = lambda question, top_k: []

    answer, sources = service.answer("知识库之外的问题")

    assert answer == REFUSAL
    assert sources == []


def test_complete_rag_flow_with_mocked_models(tmp_path, monkeypatch):
    service = RAGService(FaissStore(tmp_path))
    monkeypatch.setattr(config, "API_KEY", "test-key")
    monkeypatch.setattr(service, "_embed", lambda texts: [[1.0, 0.0] for _ in texts])

    chunk = SimpleNamespace(delta=SimpleNamespace(content="默认 Top-K 是 4。[1]"))
    event = SimpleNamespace(choices=[chunk])
    completions = SimpleNamespace(create=lambda **kwargs: iter([event]))
    service._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    service.add_document("guide.md", "# 检索策略\n默认 Top-K 是 4。".encode("utf-8"))
    answer, sources = service.answer("默认 Top-K 是多少？")

    assert answer == "默认 Top-K 是 4。[1]"
    assert len(sources) == 1
    assert sources[0]["document_name"] == "guide.md"
    assert sources[0]["section"] == "检索策略"
