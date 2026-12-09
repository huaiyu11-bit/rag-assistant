# RAG 知识库问答助手

基于 Python、FastAPI、Streamlit 和 FAISS 的文档问答系统。支持 Markdown、TXT、PDF 文档导入，通过向量检索为大模型提供上下文，实现流式回答、来源引用和无依据拒答，并配有固定问题集与参数对照实验。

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

## 技术栈

| 模块 | 技术 |
|---|---|
| 后端 | Python、FastAPI、SSE |
| 前端 | Streamlit |
| 检索 | FAISS、NumPy |
| 模型 | OpenAI 兼容 Chat / Embedding API |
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

**自动化测试**

![8 项测试通过](screenshots/05-tests.png)

</details>

## 快速启动

要求 Python 3.10～3.12。在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
Copy-Item .env.example .env
```

编辑 `.env`，填写真实的 `LLM_API_KEY`。默认示例使用阿里云百炼的 OpenAI 兼容接口、`qwen-plus` 和 `text-embedding-v3`。切换服务商时，需要确保其同时支持配置的聊天模型和 Embedding 模型。

启动后端：

```powershell
uvicorn app.main:app --reload
```

另开一个已激活虚拟环境的终端，启动前端：

```powershell
streamlit run streamlit_app.py
```

打开 `http://localhost:8501`，上传 `sample_docs/rag-guide.md`，即可开始问答。后端接口文档位于 `http://localhost:8000/docs`。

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

当前结果为 **8 passed**。测试覆盖标题切块、窗口重叠、非法参数、FAISS 检索与中英文路径持久化、低分过滤，以及无资料时无需调用模型的拒答逻辑。测试不依赖外部模型 API。

## 项目结构

```text
app/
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
streamlit_app.py       上传、问答和引用界面
tests/                 无外部 API 依赖的单元测试
```

## 设计说明

- 文本块过大容易引入无关信息，过小则可能损失语义；重叠用于缓解边界信息截断。
- 向量经过 L2 归一化后，IndexFlatIP 的内积对应余弦相似度。
- 答案异常时先检查引用：引用不相关优先排查检索，引用正确但回答错误优先排查 Prompt 和生成。
- RAG 能减少但不能彻底消除幻觉，引用仍需用户核验。

## 当前边界

这是单机演示项目，暂未实现用户系统、文档删除、重复上传检测、异步任务队列和分布式检索。公网部署前需要增加认证授权、文件安全检查和密钥管理。
