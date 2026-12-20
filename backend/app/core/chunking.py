"""Split extracted Markdown into chunks sized for embedding.

Pure functions, no I/O: the token counter is passed in (`app.core.llm.count_text_tokens` in
the app), so tests can count words instead.

1. Lines become sections: a Markdown heading starts a new section and sets the heading path
   (`# A` then `## B` gives the path A, B). Fenced code blocks are never split at `#` lines.
   `<!-- page N -->` lines (written by `app.core.extraction`) track the page number.
2. Paragraphs that are too long are split by lines, then sentences, then words.
3. The pieces are packed into chunks of at most `max_tokens`, never across a section
   boundary. Each new chunk of a section repeats up to `overlap_tokens` from the end of
   the previous one, so a sentence cut at a boundary is still found whole.

`Chunk.embedding_text` prefixes the filename and heading path (joined by HEADING_SEPARATOR) to
what is embedded, which helps retrieval a lot: a chunk that says "it supports SSO" now says
what "it" is.
"""

import dataclasses
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from app.core.extraction import PAGE_MARKER_RE

type TokenCounter = Callable[[str], int]

HEADING_SEPARATOR = " \u203a "  # a single right-pointing angle quote
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_CHARS_PER_TOKEN = 4  # only to cut a single "word" longer than a whole chunk


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    content: str
    token_count: int
    headings: tuple[str, ...]
    page: int | None
    page_end: int | None

    def embedding_text(self, filename: str) -> str:
        """What gets embedded: the chunk prefixed with where it comes from."""
        location = HEADING_SEPARATOR.join((filename, *self.headings))
        return f"{location}\n\n{self.content}"

    def metadata(self) -> dict[str, object]:
        return {"headings": list(self.headings), "page": self.page, "page_end": self.page_end}


@dataclass(frozen=True)
class _Paragraph:
    text: str
    headings: tuple[str, ...]
    page: int | None


@dataclass(frozen=True)
class _Piece:
    """A paragraph, or a part of one. `joiner` goes between it and the piece before."""

    text: str
    tokens: int
    joiner: str
    page: int | None


def chunk_markdown(
    markdown: str,
    *,
    count_tokens: TokenCounter,
    max_tokens: int,
    overlap_tokens: int,
) -> list[Chunk]:
    """Chunks of `markdown`, in reading order."""
    max_tokens = max(max_tokens, 1)
    overlap_tokens = min(max(overlap_tokens, 0), max_tokens // 2)
    chunks: list[Chunk] = []
    section: list[_Piece] = []
    headings: tuple[str, ...] = ()
    for paragraph in _paragraphs(markdown):
        if paragraph.headings != headings:
            chunks.extend(_pack(section, headings, count_tokens, max_tokens, overlap_tokens))
            section, headings = [], paragraph.headings
        section.extend(_pieces(paragraph, count_tokens, max_tokens))
    chunks.extend(_pack(section, headings, count_tokens, max_tokens, overlap_tokens))
    return [dataclasses.replace(chunk, ordinal=i) for i, chunk in enumerate(chunks)]


# 1. Paragraphs with their heading path and page ------------------------------------------


def _paragraphs(markdown: str) -> Iterator[_Paragraph]:
    stack: list[tuple[int, str]] = []  # (level, title) of the open headings
    page: int | None = None
    lines: list[str] = []
    in_fence = False

    def flush() -> Iterator[_Paragraph]:
        text = "\n".join(lines).strip()
        lines.clear()
        if text:
            yield _Paragraph(text, tuple(title for _, title in stack), page)

    for line in markdown.splitlines():
        if _FENCE_RE.match(line):
            if not in_fence:
                yield from flush()
            lines.append(line)
            in_fence = not in_fence
            if not in_fence:
                yield from flush()
            continue
        if in_fence:
            lines.append(line)
            continue
        if marker := PAGE_MARKER_RE.match(line.strip()):
            yield from flush()
            page = int(marker.group(1))
        elif heading := _HEADING_RE.match(line):
            yield from flush()
            level = len(heading.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading.group(2)))
        elif not line.strip():
            yield from flush()
        else:
            lines.append(line)
    yield from flush()


# 2. Pieces no longer than a chunk --------------------------------------------------------


def _pieces(paragraph: _Paragraph, count: TokenCounter, max_tokens: int) -> list[_Piece]:
    parts = _split(paragraph.text, "\n\n", count, max_tokens, level=0)
    return [_Piece(text, tokens, joiner, paragraph.page) for text, tokens, joiner in parts]


# Each level splits what the previous one couldn't fit: lines, then sentences, then words.
_LEVELS: tuple[tuple[Callable[[str], list[str]], str], ...] = (
    (lambda text: text.split("\n"), "\n"),
    (lambda text: _SENTENCE_RE.split(text), " "),
    (lambda text: text.split(), " "),
)


def _split(
    text: str, joiner: str, count: TokenCounter, max_tokens: int, level: int
) -> list[tuple[str, int, str]]:
    tokens = count(text)
    if tokens <= max_tokens:
        return [(text, tokens, joiner)]
    if level == len(_LEVELS):
        return _cut(text, joiner, count, max_tokens)
    split, inner = _LEVELS[level]
    parts = [p for p in (s.strip() for s in split(text)) if p]
    if len(parts) <= 1:
        return _split(text, joiner, count, max_tokens, level + 1)
    out: list[tuple[str, int, str]] = []
    for index, part in enumerate(parts):
        out.extend(_split(part, joiner if index == 0 else inner, count, max_tokens, level + 1))
    return out


def _cut(
    text: str, joiner: str, count: TokenCounter, max_tokens: int
) -> list[tuple[str, int, str]]:
    """Last resort for one enormous "word" (a URL, base64...): cut it by characters."""
    size = max(max_tokens * _CHARS_PER_TOKEN, 1)
    parts = [text[i : i + size] for i in range(0, len(text), size)]
    return [(p, count(p), joiner if i == 0 else "") for i, p in enumerate(parts)]


# 3. Packing pieces into chunks -----------------------------------------------------------


def _pack(
    pieces: list[_Piece],
    headings: tuple[str, ...],
    count: TokenCounter,
    max_tokens: int,
    overlap_tokens: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    current: list[_Piece] = []
    size = 0
    for piece in pieces:
        if current and size + piece.tokens > max_tokens:
            chunks.append(_chunk(current, headings, count))
            current = _tail(current, overlap_tokens, room=max_tokens - piece.tokens)
            size = sum(p.tokens for p in current)
        current.append(piece)
        size += piece.tokens
    if current:  # always ends with a piece no earlier chunk holds
        chunks.append(_chunk(current, headings, count))
    return chunks


def _tail(pieces: list[_Piece], overlap_tokens: int, room: int) -> list[_Piece]:
    """The last pieces of a chunk that fit in the overlap (and next to the next piece)."""
    budget = min(overlap_tokens, room)
    tail: list[_Piece] = []
    used = 0
    for piece in reversed(pieces):
        if used + piece.tokens > budget:
            break
        tail.insert(0, piece)
        used += piece.tokens
    return tail


def _chunk(pieces: list[_Piece], headings: tuple[str, ...], count: TokenCounter) -> Chunk:
    content = pieces[0].text + "".join(p.joiner + p.text for p in pieces[1:])
    pages = [p.page for p in pieces if p.page is not None]
    return Chunk(
        ordinal=0,  # numbered by chunk_markdown
        content=content,
        token_count=count(content),
        headings=headings,
        page=pages[0] if pages else None,
        page_end=pages[-1] if pages else None,
    )
