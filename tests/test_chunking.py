import pytest

from app.chunking import parse_document, split_text


def test_markdown_is_split_by_heading():
    text = "# 第一章\n苹果是水果。\n\n# 第二章\nPython 是编程语言。"

    chunks = split_text(text, "doc-1", "guide.md", chunk_size=100, overlap=10)

    assert len(chunks) == 2
    assert chunks[0].section == "第一章"
    assert chunks[0].text == "苹果是水果。"
    assert chunks[1].section == "第二章"
    assert chunks[1].text == "Python 是编程语言。"


def test_long_section_uses_configured_window():
    chunks = split_text("一" * 25, "doc-1", "plain.txt", chunk_size=10, overlap=2)

    assert len(chunks) == 3
    assert all(len(chunk.text) <= 10 for chunk in chunks)
    assert chunks[0].text[-2:] == chunks[1].text[:2]


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        split_text("内容", "doc-1", "plain.txt", chunk_size=10, overlap=10)


def test_unsupported_document_is_rejected():
    with pytest.raises(ValueError, match="仅支持"):
        parse_document("image.png", b"not text")
