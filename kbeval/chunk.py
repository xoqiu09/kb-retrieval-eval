from bisect import bisect_right
from dataclasses import dataclass
import re


_HEADING_OR_FENCE = re.compile(
    r"^ {0,3}(?:(#{1,6})(?:[ \t]+([^\r\n]*)|(?=\r?$))|(?P<fence>`{3,}|~{3,})(?P<info>[^\r\n]*))",
    re.MULTILINE,
)
SENTENCE = re.compile(r"[^。！？!?]+[。！？!?]+")


@dataclass(frozen=True)
class Chunk:
    document: str
    title_path: tuple[str, ...]
    start: int
    end: int
    text: str

    @property
    def id(self) -> str:
        return f"{self.document}:{self.start}-{self.end}"


def _headings(text: str) -> list[tuple[int, tuple[str, ...]]]:
    headings = [(0, ())]
    stack: list[tuple[int, str]] = []
    fence = None
    for match in _HEADING_OR_FENCE.finditer(text):
        marker, info = match.group("fence", "info")
        if fence:
            if marker and marker[0] == fence[0] and len(marker) >= len(fence) and not info.strip(" \t"):
                fence = None
            continue
        if marker:
            if marker[0] == "~" or "`" not in info:
                fence = marker
            continue
        level = len(match[1])
        title = re.sub(r"(?:^|[ \t]+)#+[ \t]*$", "", match[2] or "").strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        path = tuple(title for _, title in stack)
        if match.start() == 0:
            headings[0] = (0, path)
        else:
            headings.append((match.start(), path))
    return headings


def by_heading(document: str, text: str, *, visible: str | None = None) -> list[Chunk]:
    visible = text if visible is None else visible
    headings = _headings(visible)
    following = headings[1:] + [(len(text), ())]
    chunks = []
    for (start, path), (end, next_path) in zip(headings, following):
        piece = visible[start:end]
        if not piece.strip():
            continue
        if (path and len(next_path) > len(path) and not piece.partition("\n")[2].strip()
                and not SENTENCE.search(path[-1])):
            continue
        chunks.append(Chunk(document, path, start, end, text[start:end]))
    return chunks


def fixed_width(document: str, text: str, size: int, overlap: int, *, visible: str | None = None) -> list[Chunk]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("需要满足 0 ≤ 重叠字数 < 切块字数")

    visible = text if visible is None else visible
    headings = _headings(visible)
    offsets = [offset for offset, _ in headings]
    chunks = []
    for start in range(0, len(text), size - overlap):
        end = min(start + size, len(text))
        if visible[start:end].strip():
            _, path = headings[bisect_right(offsets, start) - 1]
            chunks.append(Chunk(document, path, start, end, text[start:end]))
        if end == len(text):
            break
    return chunks


def gold_chunks(chunks: list[Chunk], spans: dict[str, list[tuple[int, int]]]) -> set[str]:
    return {
        chunk.id for chunk in chunks
        if any(chunk.start <= start and end <= chunk.end for start, end in spans.get(chunk.document, ()))
    }
