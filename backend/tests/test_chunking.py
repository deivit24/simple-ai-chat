"""Chunking and text extraction: pure functions, no services involved."""

import io
import itertools
import re
from pathlib import Path

import docx
import pytest

from app.core.chunking import HEADING_SEPARATOR, chunk_markdown
from app.core.extraction import (
    CSV,
    DOCX,
    MARKDOWN,
    PDF,
    TEXT,
    ExtractionError,
    extract,
    normalize_content_type,
)


def words(text: str) -> int:
    """A token counter that's easy to reason about: one word, one token."""
    return len(text.split())


def chunks_of(markdown: str, max_tokens: int = 50, overlap: int = 0) -> list:
    return chunk_markdown(
        markdown, count_tokens=words, max_tokens=max_tokens, overlap_tokens=overlap
    )


# Chunking --------------------------------------------------------------------------------


def test_headings_set_the_path_and_split_sections() -> None:
    chunks = chunks_of(
        "Intro text.\n\n# Guide\n\nAbout the guide.\n\n## Install\n\nRun it.\n\n"
        "## Use\n\nCall it.\n\n# Other\n\nElse."
    )
    assert [(c.headings, c.content) for c in chunks] == [
        ((), "Intro text."),
        (("Guide",), "About the guide."),
        (("Guide", "Install"), "Run it."),
        (("Guide", "Use"), "Call it."),
        (("Other",), "Else."),
    ]
    assert [c.ordinal for c in chunks] == [0, 1, 2, 3, 4]


def test_the_embedded_text_says_where_the_chunk_comes_from() -> None:
    [chunk] = chunks_of("# Guide\n\n## Install\n\nRun it.")
    sep = HEADING_SEPARATOR
    assert chunk.embedding_text("manual.md") == f"manual.md{sep}Guide{sep}Install\n\nRun it."
    [plain] = chunks_of("No headings here.")
    assert plain.embedding_text("notes.txt") == "notes.txt\n\nNo headings here."


def test_chunks_respect_the_token_limit_and_overlap() -> None:
    sentences = [f"Sentence number {i} has six words." for i in range(20)]
    chunks = chunks_of(" ".join(sentences), max_tokens=20, overlap=6)
    assert all(c.token_count <= 20 for c in chunks)
    assert len(chunks) > 1
    for previous, current in itertools.pairwise(chunks):
        # Each chunk starts with the last sentence of the one before.
        assert current.content.startswith(previous.content.split(". ")[-1].rstrip("."))
    text = " ".join(c.content for c in chunks)
    assert all(s in text for s in sentences)


def test_an_enormous_word_is_cut() -> None:
    chunks = chunks_of("x" * 1000, max_tokens=10)
    assert "".join(c.content for c in chunks) == "x" * 1000


def test_code_fences_are_not_headings() -> None:
    [chunk] = chunks_of("# Code\n\n```python\n# not a heading\n\nprint(1)\n```")
    assert chunk.headings == ("Code",)
    assert chunk.content == "```python\n# not a heading\n\nprint(1)\n```"


def test_page_markers_set_page_numbers() -> None:
    chunks = chunks_of(
        "<!-- page 1 -->\n\nFirst page.\n\n<!-- page 2 -->\n\nSecond page.", max_tokens=2
    )
    assert [(c.content, c.page) for c in chunks] == [("First page.", 1), ("Second page.", 2)]
    assert "page" not in " ".join(c.content for c in chunks).replace("page.", "")
    assert chunks[0].metadata() == {"headings": [], "page": 1, "page_end": 1}


def test_empty_text_has_no_chunks() -> None:
    assert chunks_of("   \n\n  ") == []


# Extraction ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content_type", "filename", "expected"),
    [
        ("text/markdown", "a.md", MARKDOWN),
        ("text/markdown; charset=utf-8", "a.md", MARKDOWN),
        ("", "notes.md", MARKDOWN),
        ("application/octet-stream", "data.csv", CSV),
        ("text/x-markdown", "a", MARKDOWN),
        ("image/png", "photo.png", None),
        ("application/zip", "archive.zip", None),
    ],
)
def test_content_types_are_normalized(
    content_type: str, filename: str, expected: str | None
) -> None:
    assert normalize_content_type(content_type, filename) == expected


def write(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "upload"
    path.write_bytes(data)
    return path


def minimal_pdf(*pages: str) -> bytes:
    """A small valid PDF with one line of text per page."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    font = 3 + 2 * len(pages)
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + 2 * i} 0 R "
            f"/Resources << /Font << /F1 {font} 0 R >> >> >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out, offsets = io.BytesIO(), []
    out.write(b"%PDF-1.4\n")
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{number} 0 obj\n{body}\nendobj\n".encode())
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        out.write(f"{offset:010d} 00000 n \n".encode())
    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    )
    return out.getvalue()


def test_pdf_pages_are_kept(tmp_path: Path) -> None:
    extracted = extract(write(tmp_path, minimal_pdf("Hello page one", "Bye page two")), PDF)
    assert extracted.page_count == 2
    assert extracted.content_type == PDF
    chunks = chunks_of(extracted.markdown, max_tokens=3)
    assert [(c.content, c.page) for c in chunks] == [("Hello page one", 1), ("Bye page two", 2)]


def test_docx_headings_become_markdown(tmp_path: Path) -> None:
    document = docx.Document()
    document.add_heading("Handbook", level=1)
    document.add_paragraph("Welcome aboard.")
    document.add_heading("Holidays", level=2)
    document.add_paragraph("25 days a year.")
    buffer = io.BytesIO()
    document.save(buffer)
    extracted = extract(write(tmp_path, buffer.getvalue()), DOCX)
    assert extracted.markdown == "# Handbook\n\nWelcome aboard.\n\n## Holidays\n\n25 days a year."


def test_the_real_type_wins_over_the_declared_one(tmp_path: Path) -> None:
    extracted = extract(write(tmp_path, minimal_pdf("Renamed")), TEXT)
    assert extracted.content_type == PDF
    assert "Renamed" in extracted.markdown


@pytest.mark.parametrize(
    ("data", "declared", "message"),
    [
        (b"just some text", PDF, "The file is not a valid PDF"),
        (b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, TEXT, "Unsupported file type (image/png)"),
        (b"text\x00with nul", TEXT, "The file is not a text file"),
        (b"%PDF-1.4\ngarbage", PDF, "The PDF could not be read"),
        (b"   \n\n ", TEXT, "No text found in the file"),
    ],
)
def test_unreadable_files_raise_readable_errors(
    tmp_path: Path, data: bytes, declared: str, message: str
) -> None:
    with pytest.raises(ExtractionError, match=re.escape(message)):
        extract(write(tmp_path, data), declared)


def test_html_drops_scripts_and_keeps_headings(tmp_path: Path) -> None:
    html = (
        b"<html><head><title>x</title><script>alert(1)</script></head>"
        b"<body><h2>Hi</h2><p>Text</p></body></html>"
    )
    extracted = extract(write(tmp_path, html), "text/html")
    assert extracted.markdown == "## Hi\n\nText"


def test_legacy_encodings_are_decoded(tmp_path: Path) -> None:
    extracted = extract(write(tmp_path, "café".encode("latin-1")), TEXT)
    assert extracted.markdown == "café"
