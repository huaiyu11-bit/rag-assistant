import json
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.agent import AgentService
from app.rag import RAGService

app = FastAPI(title="RAG 知识库问答助手", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],
    allow_methods=["*"],
    allow_headers=["*"],
)
service = RAGService()
agent_service = AgentService(service)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)


class AgentRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "document_chunks": len(service.store.metadata)}


@app.get("/api/documents")
def documents() -> list[dict]:
    return service.store.list_documents()


@app.post("/api/documents")
async def upload_document(file: UploadFile = File(...)) -> dict:
    filename = Path(file.filename or "").name
    if Path(filename).suffix.lower() not in {".md", ".txt", ".pdf"}:
        raise HTTPException(status_code=400, detail="仅支持 Markdown、TXT 和 PDF 文件")
    content = await file.read(10 * 1024 * 1024 + 1)
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="文件不能超过 10 MB")
    try:
        return service.add_document(filename, content)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/chat/stream")
def chat(request: ChatRequest) -> StreamingResponse:
    def generate():
        try:
            for event in service.stream_answer(request.question.strip(), request.top_k):
                event_type = event["type"]
                data = json.dumps(event["data"], ensure_ascii=False)
                yield f"event: {event_type}\ndata: {data}\n\n"
        except Exception as exc:
            data = json.dumps(str(exc), ensure_ascii=False)
            yield f"event: error\ndata: {data}\n\n"

    return StreamingResponse(
        generate(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/agent/chat")
def agent_chat(request: AgentRequest) -> dict:
    try:
        return agent_service.run(request.question.strip())
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
