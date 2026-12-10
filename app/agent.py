import ast
import json
import operator
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError

from app import config
from app.rag import RAGService

AGENT_SYSTEM_PROMPT = """你是一个严谨的工具调用 Agent。
凡涉及系统配置、默认 Top-K 或文档内容的事实，必须先调用 search_knowledge_base 检索；即使工具参数 Schema 中出现默认值，也不能把它当作文档事实或直接回答。
文档清单问题调用 list_documents，数学计算必须调用 calculator。
组合任务按依赖顺序调用多个工具，再综合工具结果作答，不得跳过必需工具。
最终使用简体中文，知识库事实注明文档名和章节。"""

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def calculate_expression(expression: str) -> int | float:
    """计算白名单数学表达式，不执行任意 Python 代码。"""
    if len(expression) > 200:
        raise ValueError("表达式不能超过 200 个字符")

    def evaluate(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            return _BINARY_OPERATORS[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](evaluate(node.operand))
        raise ValueError("仅支持数字、括号、正负号及加减乘除")

    result = evaluate(ast.parse(expression, mode="eval"))
    if isinstance(result, float) and result.is_integer():
        return int(result)
    return result


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)


class AgentService:
    def __init__(self, rag_service: RAGService):
        self.rag_service = rag_service
        self._agent = None
        self.tools = self._build_tools()

    def _build_tools(self):
        @tool
        def search_knowledge_base(query: str, top_k: int = 4) -> str:
            """从知识库检索相关文档片段。query 是检索问题；top_k 仅控制本次返回数量（1～10），不代表文档中的配置。"""
            try:
                if not 1 <= top_k <= 10:
                    raise ValueError("top_k 必须在 1～10 之间")
                sources = self.rag_service.retrieve(query, top_k=top_k)
                return json.dumps({"sources": sources}, ensure_ascii=False)
            except Exception as exc:
                return json.dumps({"error": str(exc)}, ensure_ascii=False)

        @tool
        def list_documents() -> str:
            """列出当前知识库中的文档名称和文本块数量。"""
            try:
                documents = self.rag_service.store.list_documents()
                return json.dumps({"documents": documents}, ensure_ascii=False)
            except Exception as exc:
                return json.dumps({"error": str(exc)}, ensure_ascii=False)

        @tool
        def calculator(expression: str) -> str:
            """计算加减乘除数学表达式，例如 4 * 3 或 (18 + 6) / 2。"""
            try:
                result = calculate_expression(expression)
                return json.dumps({"result": result}, ensure_ascii=False)
            except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as exc:
                return json.dumps({"error": str(exc)}, ensure_ascii=False)

        return [search_knowledge_base, list_documents, calculator]

    @property
    def agent(self):
        if self._agent is None:
            if not config.API_KEY:
                raise RuntimeError("尚未配置 LLM_API_KEY，请复制 .env.example 为 .env 后填写")
            model = ChatOpenAI(
                model=config.AGENT_CHAT_MODEL,
                api_key=config.API_KEY,
                base_url=config.BASE_URL,
                temperature=0.1,
            )
            self._agent = create_agent(
                model=model,
                tools=self.tools,
                system_prompt=AGENT_SYSTEM_PROMPT,
            )
        return self._agent

    def run(self, question: str) -> dict:
        try:
            result = self.agent.invoke(
                {"messages": [{"role": "user", "content": question}]},
                config={"recursion_limit": 12},
            )
        except GraphRecursionError:
            return {"answer": "Agent 已达到最大工具调用轮次，请缩小任务范围后重试。", "trace": []}

        answer = ""
        trace = []
        calls_by_id = {}
        round_number = 0
        for message in result["messages"]:
            if isinstance(message, AIMessage):
                if message.tool_calls:
                    round_number += 1
                    for call in message.tool_calls:
                        item = {
                            "round": round_number,
                            "name": call["name"],
                            "arguments": call["args"],
                            "tool_call_id": call["id"],
                        }
                        trace.append(item)
                        calls_by_id[call["id"]] = item
                elif message.content:
                    answer = _content_text(message.content)
            elif isinstance(message, ToolMessage):
                item = calls_by_id.get(message.tool_call_id)
                if item is None:
                    continue
                try:
                    tool_result = json.loads(message.content)
                except (TypeError, json.JSONDecodeError):
                    tool_result = message.content
                if isinstance(tool_result, dict) and "error" in tool_result:
                    item["error"] = tool_result["error"]
                else:
                    item["result"] = tool_result

        return {"answer": answer or "Agent 未生成最终答案。", "trace": trace}
