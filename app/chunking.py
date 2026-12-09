import re
from dataclasses import asdict, dataclass


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    document_name: str
    section: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def parse_document(filename: str, content: bytes) -> str:
    suffix = filename.lower().rsplit(".", 1)[-1]
    if suffix in {"md", "txt"}:
        text = content.decode("utf-8-sig")
    elif suffix == "pdf":
        import fitz

        with fitz.open(stream=content, filetype="pdf") as pdf:
            text = "\n\n".join(page.get_text() for page in pdf)
    else:
        raise ValueError("仅支持 Markdown、TXT 和 PDF 文件")

    if not text.strip():
        raise ValueError("文档中没有可读取的文本")
    return text


def _split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size 必须大于 0，且 overlap 必须小于 chunk_size")

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            candidates = [
                text.rfind(separator, start + chunk_size // 2, end)
                for separator in ("\n\n", "。", "！", "？", ". ", "\n", " ")
            ]
            split_at = max(candidates)
            if split_at > start:
                end = split_at + 1

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def split_text(text: str, document_id: str, document_name: str,
               chunk_size: int = 500, overlap: int = 80) -> list[Chunk]:
    """Split Markdown by headings first, then split oversized sections."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    sections: list[tuple[str, str]] = []
    heading = "全文"
    body: list[str] = []

    for line in text.splitlines():
        match = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
        if match:
            if "".join(body).strip():
                sections.append((heading, "\n".join(body).strip()))
            heading = match.group(1).strip()
            body = []
        else:
            body.append(line)
    if "".join(body).strip():
        sections.append((heading, "\n".join(body).strip()))

    chunks: list[Chunk] = []
    for section, section_text in sections or [("全文", text.strip())]:
        for piece in _split_long_text(section_text, chunk_size, overlap):
            chunk_id = f"{document_id}-{len(chunks)}"
            chunks.append(Chunk(
                chunk_id=chunk_id,
                document_id=document_id,
                document_name=document_name,
                section=section,
                text=piece,
            ))
    return chunks
