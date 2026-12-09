import json
import threading
from pathlib import Path

import faiss
import numpy as np


class FaissStore:
    def __init__(self, storage_dir: Path):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.storage_dir / "index.faiss"
        self.metadata_path = self.storage_dir / "metadata.json"
        self._lock = threading.Lock()
        self.index = None
        self.metadata: list[dict] = []
        self._load()

    def _load(self) -> None:
        if self.index_path.exists() and self.metadata_path.exists():
            serialized = np.frombuffer(self.index_path.read_bytes(), dtype=np.uint8)
            self.index = faiss.deserialize_index(serialized)
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def add(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        if not chunks or len(chunks) != len(embeddings):
            raise ValueError("文本块和向量不能为空，且数量必须一致")

        vectors = np.asarray(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)
        with self._lock:
            if self.index is None:
                self.index = faiss.IndexFlatIP(vectors.shape[1])
            elif self.index.d != vectors.shape[1]:
                raise ValueError("新向量维度与现有索引不一致，请检查 Embedding 模型配置")
            self.index.add(vectors)
            self.metadata.extend(chunks)
            serialized = faiss.serialize_index(self.index)
            self.index_path.write_bytes(serialized.tobytes())
            self.metadata_path.write_text(
                json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    def search(self, embedding: list[float], top_k: int = 4,
               min_score: float = 0.25) -> list[dict]:
        if self.index is None or self.index.ntotal == 0:
            return []

        query = np.asarray([embedding], dtype=np.float32)
        faiss.normalize_L2(query)
        scores, indices = self.index.search(query, min(top_k, self.index.ntotal))
        results = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0 or score < min_score:
                continue
            item = dict(self.metadata[index])
            item["score"] = round(float(score), 4)
            results.append(item)
        return results

    def list_documents(self) -> list[dict]:
        documents: dict[str, dict] = {}
        for item in self.metadata:
            doc = documents.setdefault(item["document_id"], {
                "document_id": item["document_id"],
                "document_name": item["document_name"],
                "chunk_count": 0,
            })
            doc["chunk_count"] += 1
        return list(documents.values())
