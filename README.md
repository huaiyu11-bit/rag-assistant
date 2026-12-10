# RAG 知识库与工具调用 Agent

基于 Python、FastAPI、Streamlit、FAISS 和 LangChain 的进阶项目。原生 RAG 支持多格式文档导入、流式回答、来源引用和无依据拒答；LangChain Agent 能够自主选择和组合知识库检索、文档列表与安全计算器工具，并展示完整调用轨迹。

## 项目演示

上传示例文档后，提问“默认 Top-K 是多少？”。系统返回答案，并展示命中文档、章节、原文及相似度。

![RAG 知识库问答演示](screenshots/01-answer-with-citation.png)

## 核心功能

- **文档处理**：解析 Markdown、TXT、PDF，优先按 Markdown 标题切块
- **向量检索**：通过 OpenAI 兼容接口生成 Embedding，使用 FAISS 检索并持久化
- **流式问答**：FastAPI 提供 SSE 接口，Streamlit 逐段展示回答
- **来源引用**：展示文档名、章节、原文和相似度，便于核验
- **无依据拒答**：检索为空时直接拒答，资料不足时通过 Prompt 约束拒答
- **效果评测**：20 条固定问题覆盖检索、回答和越界拒答，支持参数对照实验
- **工具调用 Agent**：使用 LangChain `create_agent` 和三个本地 Tools，支持多工具组合任务
- **调用轨迹**：展示每轮工具名称、JSON 参数、执行结果及错误，便于解释和排障

## 技术栈

| 模块 | 技术 |
|---|---|
| 后端 | Python、FastAPI、SSE |
| 前端 | Streamlit |
| 检索 | FAISS、NumPy |
| 模型 | OpenAI 兼容 Chat / Embedding API |
| Agent | LangChain、LangChain OpenAI、Function Calling |
| 文档解析 | PyMuPDF |
| 测试 | pytest |

## 系统架构

```mermaid
flowchart LR
    A[Markdown / TXT / PDF] --> B[解析与标题切块]
    B --> C[Embedding API]
    C --> D[(FAISS + 元数据)]
    Q[用户问题] --> E[查询向量]
    E --> D
    D --> F[Top-K 相关文本]
    F --> G[约束 Prompt]
    G --> H[聊天模型]
    H --> I[SSE 流式答案]
    F --> J[来源引用]
```

Agent 模式复用同一个知识库，由模型根据任务选择工具：

```mermaid
flowchart LR
    Q[用户任务] --> A[LangChain Agent]
    A -->|文档事实| K[search_knowledge_base]
    K --> R[RAGService.retrieve]
    R --> F[(FAISS)]
    A -->|文档清单| L[list_documents]
    A -->|数学计算| C[calculator]
    K --> M[模型综合工具结果]
    L --> M
    C --> M
    M --> O[最终答案 + 调用轨迹]
```

可演示组合任务：`请根据知识库回答：默认 Top-K 是多少，再把它乘以 3？`。真实浏览器验证中，Agent 第一轮调用知识库工具得到 4，第二轮调用计算器得到 12。计算器通过 AST 白名单实现，不使用 `eval`。

![Agent 先检索后计算的真实调用轨迹](screenshots/06-agent-tool-trace.jpg)

## 真实评测结果

评测集包含 18 道知识库问题和 2 道越界拒答问题。以下结果来自示例文档 `sample_docs/rag-guide.md`，并非通用数据集上的准确率。

| Top-K | 检索命中率 | 答案关键词通过率 | 拒答通过率 | 原始结果 |
|---:|---:|---:|---:|---|
| 2 | 100% | 100% | 100% | [results-topk2.json](eval/results-topk2.json) |
| 4 | 100% | 100% | 100% | [results.json](eval/results.json) |

实验表明，在当前结构清晰的小型知识库中，Top-K = 2 已能满足测试需求；Top-K = 4 没有带来指标提升，还会引入更多上下文。文档更复杂时仍需重新评测。

`answer_keyword_pass_rate` 只检查预设关键词是否全部出现，适合低成本回归，不等同于人工评审的答案正确率。

<details>
<summary>查看评测与测试截图</summary>

**Top-K = 4**

![Top-K 4 评测结果](screenshots/03-evaluation-topk4.png)

**Top-K = 2**

![Top-K 2 评测结果](screenshots/04-evaluation-topk2.png)

**早期 RAG 自动化测试（当前已扩展到 15 项）**

![RAG 阶段 8 项测试通过](screenshots/05-tests.png)

</details>

## 快速启动

要求 Python 3.10～3.12。在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
Copy-Item .env.example .env
```

编辑 `.env`，填写真实的 `LLM_API_KEY`。默认示例使用阿里云百炼的 OpenAI 兼容接口、`qwen-plus` 和 `text-embedding-v3`。`AGENT_CHAT_MODEL` 可单独配置多步工具调用模型，默认 `qwen-plus`；轻量聊天模型不一定能稳定完成组合工具任务。切换服务商时，需要确保其同时支持配置的聊天模型、Function Calling 和 Embedding 模型。

启动后端：

```powershell
uvicorn app.main:app --reload
```

另开一个已激活虚拟环境的终端，启动前端：

```powershell
streamlit run streamlit_app.py
```

打开 `http://localhost:8501`，上传 `sample_docs/rag-guide.md`，即可开始问答。页面顶部可切换“RAG 问答”和“Agent 工具调用”模式；后端接口文档位于 `http://localhost:8000/docs`，Agent JSON 接口为 `POST /api/agent/chat`。

## 运行评测

使用默认参数完成完整评测：

```powershell
python scripts/evaluate.py --output eval/results.json
```

进行 Top-K = 2 的对照实验：

```powershell
python scripts/evaluate.py --top-k 2 --output eval/results-topk2.json
```

只评测检索，不调用聊天模型：

```powershell
python scripts/evaluate.py --skip-generation
```

每次评测使用独立临时索引，不会修改当前演示知识库。评测过程需要真实的模型 API 配置。

## 自动化测试

```powershell
python -m pytest
```

当前结果为 **15 passed**。测试覆盖标题切块、窗口重叠、FAISS 检索与中英文路径持久化、低分过滤、无资料拒答，以及 Agent 直接回答、多轮工具轨迹、工具错误、安全计算和调用超限。单元测试不依赖外部模型 API。

## 项目结构

```text
app/
  agent.py             LangChain Agent、Tools、安全计算与轨迹解析
  chunking.py          文档解析与切块
  config.py            环境配置
  main.py              FastAPI 接口与 SSE
  rag.py               Embedding、检索、Prompt 与生成
  store.py             FAISS 索引与元数据持久化
eval/
  questions.json       固定评测问题集
  results*.json        真实评测结果
sample_docs/           示例知识库
screenshots/           演示、评测与测试截图
scripts/evaluate.py    参数化评测脚本
streamlit_app.py       文档管理、RAG 问答和 Agent 调用轨迹界面
tests/                 无外部 API 依赖的单元测试
```

## 设计说明

- 文本块过大容易引入无关信息，过小则可能损失语义；重叠用于缓解边界信息截断。
- 向量经过 L2 归一化后，IndexFlatIP 的内积对应余弦相似度。
- 答案异常时先检查引用：引用不相关优先排查检索，引用正确但回答错误优先排查 Prompt 和生成。
- RAG 能减少但不能彻底消除幻觉，引用仍需用户核验。
- Agent 的工具 Schema 是能力说明，不是知识库事实；涉及文档内容时必须实际检索，不能根据工具默认值猜测。
- Agent 目前采用非流式 JSON 接口，重点展示工具选择、多轮依赖和可观测轨迹；RAG 模式仍保留 SSE 流式回答。

## 当前边界

这是单机演示项目，暂未实现用户系统、文档删除、重复上传检测、异步任务队列和分布式检索。公网部署前需要增加认证授权、文件安全检查和密钥管理。
