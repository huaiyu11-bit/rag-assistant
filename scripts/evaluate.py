import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.rag import REFUSAL, RAGService  # noqa: E402
from app.store import FaissStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在隔离的临时知识库上运行固定问题集评测")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--skip-generation", action="store_true", help="只评测检索，不调用聊天模型")
    parser.add_argument("--output", type=Path, help="可选的结果 JSON 保存路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.chunk_size <= 0 or not 0 <= args.chunk_overlap < args.chunk_size:
        raise ValueError("chunk-size 必须大于 0，且 overlap 必须大于等于 0、小于 chunk-size")
    if not 1 <= args.top_k <= 10:
        raise ValueError("top-k 必须在 1 到 10 之间")

    config.CHUNK_SIZE = args.chunk_size
    config.CHUNK_OVERLAP = args.chunk_overlap
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    documents = sorted((ROOT / "sample_docs").glob("*.md"))

    with tempfile.TemporaryDirectory(prefix="rag-eval-") as temp_dir:
        service = RAGService(FaissStore(Path(temp_dir)))
        for path in documents:
            service.add_document(path.name, path.read_bytes())

        results = []
        for item in questions:
            if args.skip_generation:
                answer = None
                sources = service.retrieve(item["question"], args.top_k)
            else:
                answer, sources = service.answer(item["question"], args.top_k)

            expected_source = item["expected_source"]
            if expected_source is None:
                retrieval_hit = None
            else:
                retrieval_hit = any(
                    source["document_name"] == expected_source
                    and item["expected_section"] in source["section"]
                    for source in sources
                )

            answer_pass = None
            if answer is not None:
                if expected_source is None:
                    answer_pass = REFUSAL in answer
                else:
                    answer_pass = all(keyword.lower() in answer.lower() for keyword in item["answer_keywords"])

            results.append({
                "question": item["question"],
                "retrieval_hit": retrieval_hit,
                "answer_pass": answer_pass,
                "answer": answer,
                "sources": [{
                    "document_name": source["document_name"],
                    "section": source["section"],
                    "score": source["score"],
                } for source in sources],
            })

    answerable = [item for item in results if item["retrieval_hit"] is not None]
    generated = [item for item in results if item["answer_pass"] is not None]
    refusal_cases = [item for item in generated if item["retrieval_hit"] is None]
    report = {
        "config": {
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "top_k": args.top_k,
            "generation_enabled": not args.skip_generation,
        },
        "metrics": {
            "total_questions": len(results),
            "retrieval_hit_rate": round(sum(item["retrieval_hit"] for item in answerable) / len(answerable), 4),
            "answer_keyword_pass_rate": round(sum(item["answer_pass"] for item in generated) / len(generated), 4) if generated else None,
            "refusal_pass_rate": round(sum(item["answer_pass"] for item in refusal_cases) / len(refusal_cases), 4) if refusal_cases else None,
        },
        "results": results,
    }
    output = json.dumps(report, ensure_ascii=False, indent=2)
    print(output)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
