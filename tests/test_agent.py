import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from app.agent import AgentService, calculate_expression
from app.rag import RAGService
from app.store import FaissStore


class FakeAgent:
    def __init__(self, messages=None, error=None):
        self.messages = messages or []
        self.error = error

    def invoke(self, *_args, **_kwargs):
        if self.error:
            raise self.error
        return {"messages": self.messages}


def make_service(tmp_path, messages=None, error=None):
    service = AgentService(RAGService(FaissStore(tmp_path)))
    service._agent = FakeAgent(messages, error)
    return service


def tool_call(call_id, name, args):
    return [{"id": call_id, "name": name, "args": args, "type": "tool_call"}]


def test_calculator_supports_basic_expressions():
    assert calculate_expression("(18 + 6) / 2") == 12
    assert calculate_expression("-4 * 3") == -12


def test_calculator_rejects_unsafe_expressions():
    for expression in ["__import__('os')", "2 ** 3", "open('secret.txt')"]:
        with pytest.raises(ValueError):
            calculate_expression(expression)


def test_langchain_tools_reuse_rag_and_document_store(tmp_path):
    service = make_service(tmp_path)
    service.rag_service.retrieve = lambda query, top_k: [{
        "document_name": "guide.md",
        "section": "检索策略",
        "text": "默认 Top-K 是 4。",
        "score": 0.9,
    }]
    service.rag_service.store.metadata = [{
        "document_id": "doc-1", "document_name": "guide.md", "chunk_id": "chunk-1",
    }]
    tools = {item.name: item for item in service.tools}

    search_result = json.loads(tools["search_knowledge_base"].invoke({"query": "默认配置", "top_k": 2}))
    documents = json.loads(tools["list_documents"].invoke({}))
    calculation = json.loads(tools["calculator"].invoke({"expression": "4 * 3"}))

    assert search_result["sources"][0]["section"] == "检索策略"
    assert documents["documents"][0]["chunk_count"] == 1
    assert calculation["result"] == 12


def test_agent_returns_direct_answer_without_tools(tmp_path):
    service = make_service(tmp_path, [AIMessage(content="可以直接回答。")])

    result = service.run("你好")

    assert result == {"answer": "可以直接回答。", "trace": []}


def test_agent_formats_multi_round_tool_trace(tmp_path):
    messages = [
        AIMessage(content="", tool_calls=tool_call("call-search", "search_knowledge_base", {"query": "默认 Top-K"})),
        ToolMessage(content=json.dumps({"sources": [{"section": "检索策略", "text": "默认 Top-K 是 4。"}]}), tool_call_id="call-search"),
        AIMessage(content="", tool_calls=tool_call("call-calc", "calculator", {"expression": "4 * 3"})),
        ToolMessage(content=json.dumps({"result": 12}), tool_call_id="call-calc"),
        AIMessage(content="默认 Top-K 是 4，乘以 3 等于 12。"),
    ]
    service = make_service(tmp_path, messages)

    result = service.run("默认 Top-K 是多少，再乘以 3")

    assert result["answer"].endswith("12。")
    assert [step["name"] for step in result["trace"]] == ["search_knowledge_base", "calculator"]
    assert [step["round"] for step in result["trace"]] == [1, 2]
    assert result["trace"][1]["result"]["result"] == 12


def test_agent_preserves_tool_errors_in_trace(tmp_path):
    messages = [
        AIMessage(content="", tool_calls=tool_call("call-calc", "calculator", {"expression": "1 / 0"})),
        ToolMessage(content=json.dumps({"error": "division by zero"}), tool_call_id="call-calc"),
        AIMessage(content="表达式不能除以零。"),
    ]
    service = make_service(tmp_path, messages)

    result = service.run("计算 1 / 0")

    assert result["trace"][0]["error"] == "division by zero"


def test_agent_returns_clear_message_at_recursion_limit(tmp_path):
    service = make_service(tmp_path, error=GraphRecursionError("limit"))

    result = service.run("重复执行")

    assert "最大工具调用轮次" in result["answer"]
