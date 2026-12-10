import json

import httpx
import streamlit as st

from app.rag import REFUSAL

API_URL = "http://localhost:8000"
TIMEOUT = httpx.Timeout(120, connect=10)

st.set_page_config(page_title="RAG 与 Agent 助手", layout="wide")
st.title("RAG 知识库与工具调用 Agent")
mode = st.radio("工作模式", ["RAG 问答", "Agent 工具调用"], horizontal=True)
if mode == "RAG 问答":
    st.caption("回答严格基于已上传文档，并展示引用来源；资料不足时明确拒答。")
else:
    st.caption("由 LangChain Agent 自主选择知识库、文档列表和计算器工具，并展示调用轨迹。")


def error_detail(response: httpx.Response) -> str:
    try:
        return response.json().get("detail", response.text)
    except (ValueError, AttributeError):
        return response.text


def render_trace(trace: list[dict]) -> None:
    for step in trace:
        with st.expander(f"第 {step['round']} 轮 · {step['name']}", expanded=True):
            st.markdown("**调用参数**")
            st.json(step["arguments"])
            if "error" in step:
                st.error(step["error"])
            else:
                st.markdown("**工具结果**")
                result = step.get("result")
                if isinstance(result, (dict, list)):
                    st.json(result)
                else:
                    st.code(str(result))


with st.sidebar:
    st.header("知识库管理")
    uploaded = st.file_uploader("上传 Markdown、TXT 或 PDF（最大 10 MB）", type=["md", "txt", "pdf"])
    if st.button("导入文档", disabled=uploaded is None, use_container_width=True):
        try:
            response = httpx.post(
                f"{API_URL}/api/documents",
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                timeout=TIMEOUT,
            )
            if response.is_success:
                result = response.json()
                st.success(f"已导入 {result['document_name']}，生成 {result['chunk_count']} 个文本块")
            else:
                st.error(error_detail(response))
        except httpx.HTTPError as exc:
            st.error(f"导入失败：{exc}")

    if mode == "RAG 问答":
        top_k = st.slider("检索文本块数量 Top-K", min_value=1, max_value=10, value=4)
    st.subheader("已导入文档")
    try:
        response = httpx.get(f"{API_URL}/api/documents", timeout=TIMEOUT)
        response.raise_for_status()
        documents = response.json()
        if documents:
            for doc in documents:
                st.write(f"**{doc['document_name']}**  \n{doc['chunk_count']} 个文本块")
        else:
            st.info("尚未导入文档")
    except httpx.HTTPError:
        st.warning("后端未启动，请先运行 uvicorn app.main:app --reload")

if mode == "RAG 问答":
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            for source in message.get("sources", []):
                with st.expander(f"引用 [{source['index']}] {source['document_name']} · {source['section']}"):
                    st.caption(f"相似度：{source['score']}")
                    st.write(source["text"])

    if question := st.chat_input("输入一个与知识库相关的问题"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            answer = ""
            sources = []
            error = None
            try:
                with httpx.Client(timeout=TIMEOUT) as client:
                    with client.stream(
                        "POST", f"{API_URL}/api/chat/stream",
                        json={"question": question, "top_k": top_k},
                    ) as response:
                        response.raise_for_status()
                        event_type = "message"
                        for line in response.iter_lines():
                            if line.startswith("event:"):
                                event_type = line.split(":", 1)[1].strip()
                            elif line.startswith("data:"):
                                data = json.loads(line.split(":", 1)[1].strip())
                                if event_type == "sources":
                                    sources = data
                                elif event_type == "token":
                                    answer += data
                                    placeholder.markdown(answer + "▌")
                                elif event_type == "error":
                                    raise RuntimeError(data)
                if answer.strip() == REFUSAL:
                    sources = []
                placeholder.markdown(answer)
                for source in sources:
                    with st.expander(f"引用 [{source['index']}] {source['document_name']} · {source['section']}"):
                        st.caption(f"相似度：{source['score']}")
                        st.write(source["text"])
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                error = str(exc)
                placeholder.error(f"问答失败：{error}")

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer if not error else f"问答失败：{error}",
                "sources": sources,
            })
else:
    if "agent_messages" not in st.session_state:
        st.session_state.agent_messages = []

    for message in st.session_state.agent_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            render_trace(message.get("trace", []))

    if task := st.chat_input("给 Agent 一个任务，例如：默认 Top-K 是多少，再把它乘以 3"):
        st.session_state.agent_messages.append({"role": "user", "content": task})
        with st.chat_message("user"):
            st.markdown(task)

        with st.chat_message("assistant"):
            answer = ""
            trace = []
            error = None
            try:
                with st.spinner("Agent 正在选择工具并执行任务..."):
                    response = httpx.post(
                        f"{API_URL}/api/agent/chat",
                        json={"question": task},
                        timeout=TIMEOUT,
                    )
                if not response.is_success:
                    raise RuntimeError(error_detail(response))
                result = response.json()
                answer = result["answer"]
                trace = result["trace"]
                st.markdown(answer)
                render_trace(trace)
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                error = str(exc)
                st.error(f"Agent 执行失败：{error}")

            st.session_state.agent_messages.append({
                "role": "assistant",
                "content": answer if not error else f"Agent 执行失败：{error}",
                "trace": trace,
            })
