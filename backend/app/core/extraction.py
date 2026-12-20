"""Turn an uploaded file into Markdown text for the knowledge base.

Parsers: one small library per format instead of an all-in-one converter.

- PDF: `pypdf`. Pure Python and reads page by page, so every chunk can carry its page
  number for citations. (`markitdown` reads PDFs with pdfminer as one stream, with no pages.)
- DOCX: `python-docx`. Heading styles become Markdown headings, which the chunker follows.
- HTML: `beautifulsoup4` + `markdownify` (scripts and styles dropped, headings kept).
- Plain text, Markdown and CSV: decoded as they are.
- Type sniffing: `filetype` reads magic bytes in pure Python, so the image needs no
  `libmagic`. The real type wins over the declared one: a PDF renamed to .txt is read as a PDF.

`markitdown` would cover more formats with one dependency, but it pulls in `magika` (and
onnxruntime) and loses page numbers. `docling` or `unstructured` are the heavier options
for complex layouts and OCR: plug them in as another entry of `_PARSERS`.

Pages are kept in the Markdown as `<!-- page N -->` lines, so the stored `extracted.md` can be
chunked again later without parsing the original.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import docx
import filetype
from bs4 import BeautifulSoup
from docx.table import Table
from docx.text.paragraph import Paragraph
from markdownify import MarkdownConverter
from pypdf import PdfReader

PDF = "application/pdf"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
TEXT = "text/plain"
MARKDOWN = "text/markdown"
CSV = "text/csv"
HTML = "text/html"

PAGE_MARKER_RE = re.compile(r"^<!-- page (\d+) -->$")
_SNIFF_BYTES = 8192


class ExtractionError(Exception):
    """The file can't be read. The message is shown to users; retrying won't help."""


@dataclass(frozen=True)
class FileType:
    label: str
    extensions: tuple[str, ...]
    binary: bool


# The upload allow-list: every type here has a parser below.
FILE_TYPES: dict[str, FileType] = {
    PDF: FileType("PDF", (".pdf",), binary=True),
    DOCX: FileType("Word document", (".docx",), binary=True),
    TEXT: FileType("text file", (".txt", ".text", ".log"), binary=False),
    MARKDOWN: FileType("Markdown file", (".md", ".markdown"), binary=False),
    CSV: FileType("CSV file", (".csv",), binary=False),
    HTML: FileType("HTML page", (".html", ".htm"), binary=False),
}
_ALIASES = {
    "text/x-markdown": MARKDOWN,
    "application/csv": CSV,
    "text/x-csv": CSV,
    "application/xhtml+xml": HTML,
}
_BY_EXTENSION = {ext: name for name, kind in FILE_TYPES.items() for ext in kind.extensions}


@dataclass(frozen=True)
class Extracted:
    markdown: str
    content_type: str  # the sniffed type, which may differ from the declared one
    page_count: int | None


def page_marker(number: int) -> str:
    return f"<!-- page {number} -->"


def normalize_content_type(content_type: str | None, filename: str) -> str | None:
    """The allowed type for an upload, or None if it isn't supported.

    Browsers often send "" or application/octet-stream for .md or .csv, so the file
    extension decides when the declared type isn't one of ours.
    """
    base = (content_type or "").split(";", 1)[0].strip().lower()
    base = _ALIASES.get(base, base)
    if base in FILE_TYPES:
        return base
    return _BY_EXTENSION.get(Path(filename).suffix.lower())


def sniff(path: Path, declared: str) -> str:
    """The real type of the file, from its magic bytes. Raises ExtractionError."""
    with path.open("rb") as file:
        head = file.read(_SNIFF_BYTES)
    kind = filetype.guess(head)
    real = kind.mime if kind else None
    if real == "application/zip" and declared == DOCX:
        return DOCX  # python-docx checks the rest
    if real in FILE_TYPES:
        return real
    if real is not None:
        raise ExtractionError(f"Unsupported file type ({real})")
    if FILE_TYPES[declared].binary:
        raise ExtractionError(f"The file is not a valid {FILE_TYPES[declared].label}")
    if b"\x00" in head:
        raise ExtractionError("The file is not a text file")
    return declared


def extract(path: Path, declared: str) -> Extracted:
    """Markdown text of the file at `path`. Raises ExtractionError with a readable message."""
    content_type = sniff(path, declared)
    try:
        markdown, page_count = _PARSERS[content_type](path)
    except ExtractionError:
        raise
    except Exception as exc:  # parsers raise anything on malformed files
        label = FILE_TYPES[content_type].label
        raise ExtractionError(f"The {label} could not be read: it may be damaged") from exc
    markdown = _tidy(markdown)
    if not _without_page_markers(markdown):
        raise ExtractionError("No text found in the file")
    return Extracted(markdown=markdown, content_type=content_type, page_count=page_count)


# Parsers ---------------------------------------------------------------------------------


def _pdf(path: Path) -> tuple[str, int]:
    reader = PdfReader(path)
    if reader.is_encrypted and not reader.decrypt(""):
        raise ExtractionError("The PDF is password protected")
    pages = [
        f"{page_marker(number)}\n\n{(page.extract_text() or '').strip()}"
        for number, page in enumerate(reader.pages, start=1)
    ]
    text = "\n\n".join(pages)
    if not _without_page_markers(text):
        raise ExtractionError(
            "No text found in the PDF. Scanned pages need OCR, which isn't supported yet"
        )
    return text, len(reader.pages)


_HEADING_STYLE = re.compile(r"^Heading (\d)$")


def _docx(path: Path) -> tuple[str, None]:
    blocks: list[str] = []
    for block in docx.Document(str(path)).iter_inner_content():
        if isinstance(block, Paragraph):
            if text := block.text.strip():
                blocks.append(_docx_paragraph(text, block.style.name if block.style else ""))
        elif isinstance(block, Table):
            rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in block.rows]
            blocks.append("\n".join(rows))
    return "\n\n".join(blocks), None


def _docx_paragraph(text: str, style: str) -> str:
    if style == "Title":
        return f"# {text}"
    if match := _HEADING_STYLE.match(style):
        return f"{'#' * min(int(match.group(1)), 6)} {text}"
    if style.startswith("List"):
        return f"- {text}"
    return text


def _html(path: Path) -> tuple[str, None]:
    soup = BeautifulSoup(_decode(path.read_bytes()), "html.parser")
    for tag in soup(["script", "style", "noscript", "template", "svg", "iframe", "head"]):
        tag.decompose()
    return MarkdownConverter(heading_style="ATX").convert_soup(soup), None


def _text(path: Path) -> tuple[str, None]:
    return _decode(path.read_bytes()), None


_PARSERS: dict[str, Callable[[Path], tuple[str, int | None]]] = {
    PDF: _pdf,
    DOCX: _docx,
    HTML: _html,
    TEXT: _text,
    MARKDOWN: _text,
    CSV: _text,
}


# Helpers ---------------------------------------------------------------------------------


def _decode(data: bytes) -> str:
    if b"\x00" in data[:_SNIFF_BYTES]:
        raise ExtractionError("The file is not a text file")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")  # never fails; right for most legacy Western files


def _tidy(markdown: str) -> str:
    lines = (
        line.rstrip() for line in markdown.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    )
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _without_page_markers(markdown: str) -> str:
    return "".join(
        line for line in markdown.splitlines() if not PAGE_MARKER_RE.match(line.strip())
    ).strip()
