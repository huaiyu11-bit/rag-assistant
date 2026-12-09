from collections.abc import Generator
from pathlib import Path
from uuid import uuid4

from openai import OpenAI

from app import config
from app.chunking import parse_document, split_text
from app.store import FaissStore

REFUSAL = "根据现有知识库无法回答该问题。"
SYSTEM_PROMPT = """你是严谨的知识库问答助手。
只能根据用户消息中的资料回答，不得使用外部知识或猜测。
资料不足时，只回答“根据现有知识库无法回答该问题。”。
使用简体中文，并在关键事实后用 [1]、[2] 等编号标注资料来源。
不要生成资料列表，不要编造引用。"""


class RAGService:
    def __init__(self, store: FaissStore | None = None):
        self.store = store or FaissStore(Path(config.STORAGE_DIR))
        self._client: OpenAI | None = None

    @property
    def client(self) -> OpenAI:
        if not config.API_KEY:
            raise RuntimeError("尚未配置 LLM_API_KEY，请复制 .env.example 为 .env 后填写")
        if self._client is None:
            self._client = OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL)
        return self._client

    def _embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=config.EMBEDDING_MODEL, input=texts)
        return [item.embedding for item in response.data]

    def add_document(self, filename: str, content: bytes) -> dict:
        text = parse_document(filename, content)
        document_id = uuid4().hex
        chunks = split_text(
            text, document_id, Path(filename).name,
            chunk_size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP,
        )
        if not chunks:
            raise ValueError("文档切块后没有有效内容")
        inputs = [f"文档：{chunk.document_name}\n章节：{chunk.section}\n{chunk.text}" for chunk in chunks]
        embeddings = self._embed(inputs)
        self.store.add([chunk.to_dict() for chunk in chunks], embeddings)
        return {
            "document_id": document_id,
            "document_name": Path(filename).name,
            "chunk_count": len(chunks),
        }

    def retrieve(self, question: str, top_k: int = 4) -> list[dict]:
        query_embedding = self._embed([question])[0]
        return self.store.search(query_embedding, top_k=top_k, min_score=config.MIN_SCORE)

    @staticmethod
    def _build_prompt(question: str, sources: list[dict]) -> str:
        context = "\n\n".join(
            f"资料[{index}]（来源：{item['document_name']}，章节：{item['section']}）\n{item['text']}"
            for index, item in enumerate(sources, start=1)
        )
        return f"以下是回答问题时唯一可以使用的资料：\n\n{context}\n\n问题：{question}"

    def stream_answer(self, question: str, top_k: int = 4) -> Generator[dict, None, None]:
        sources = self.retrieve(question, top_k)
        public_sources = [{
            "index": index,
            "document_name": item["document_name"],
            "section": item["section"],
            "text": item["text"],
            "score": item["score"],
        } for index, item in enumerate(sources, start=1)]
        yield {"type": "sources", "data": public_sources}

        if not sources:
            yield {"type": "token", "data": REFUSAL}
            return

        stream = self.client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self._build_prompt(question, sources)},
            ],
            temperature=0.1,
            stream=True,
        )
        for event in stream:
            if event.choices and event.choices[0].delta.content:
                yield {"type": "token", "data": event.choices[0].delta.content}

    def answer(self, question: str, top_k: int = 4) -> tuple[str, list[dict]]:
        tokens = []
        sources = []
        for event in self.stream_answer(question, top_k):
            if event["type"] == "token":
                tokens.append(event["data"])
            elif event["type"] == "sources":
                sources = event["data"]
        return "".join(tokens), sources
