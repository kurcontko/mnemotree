"""Deterministic overlapping source spans; never rewrite the original text."""

import re
from bisect import bisect_left, bisect_right
from collections.abc import Sequence

from ..core.models import Chunk, digest
from ..core.protocols import Chunker

# A paragraph break, or the space after sentence-ending punctuation.
_BOUNDARY = re.compile(r"\n\s*\n|(?<=[.!?])[\"')\]]*\s+|(?<=[。！？])")  # noqa: RUF001


def fixed_spans(text: str, *, size: int, overlap: int) -> list[tuple[int, int]]:
    """Spans of ``size`` characters, each repeating the last ``overlap`` of the one before."""
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("chunk size must be positive and 0 <= overlap < size")
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        spans.append((start, end))
        if end == len(text):
            break
        start = end - overlap
    return spans


def sentence_spans(text: str, *, size: int = 1200, overlap: int = 200) -> list[tuple[int, int]]:
    """Spans of at most ``size`` characters that start and end at sentences where possible.

    A chunk ends at the last boundary in its second half, and the next one starts at the
    first boundary within the ``overlap``. Text without a boundary is cut as in
    ``fixed_spans``, so no text is dropped and no chunk exceeds ``size``.
    """
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("chunk size must be positive and 0 <= overlap < size")
    boundaries = [match.end() for match in _BOUNDARY.finditer(text)]
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            last = bisect_right(boundaries, end) - 1
            if last >= 0 and boundaries[last] > start + size // 2:
                end = boundaries[last]
        spans.append((start, end))
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
        first = bisect_left(boundaries, start)
        if first < len(boundaries) and boundaries[first] <= end:
            start = boundaries[first]
    return spans


def chunk_source(
    source_id: str,
    text: str,
    *,
    size: int,
    overlap: int,
    chunker: Chunker | None = None,
) -> list[Chunk]:
    if chunker is None:
        spans: Sequence[tuple[int, int]] = fixed_spans(text, size=size, overlap=overlap)
    else:
        spans = chunker(text)
        _check_spans(source_id, text, spans)
    return [
        Chunk(
            id=digest([source_id, start, end]),
            source_id=source_id,
            index=index,
            start=start,
            end=end,
            text=text[start:end],
        )
        for index, (start, end) in enumerate(spans)
    ]


def _check_spans(source_id: str, text: str, spans: Sequence[tuple[int, int]]) -> None:
    """Spans must advance through the text and leave out nothing but whitespace."""
    covered = 0
    previous = -1
    for start, end in spans:
        if not (previous < start < end <= len(text)):
            raise ValueError(f"chunker returned an invalid span ({start}, {end}) for {source_id}")
        if start > covered and text[covered:start].strip():
            raise ValueError(f"chunker left out text of {source_id} before position {start}")
        previous = start
        covered = max(covered, end)
    if text[covered:].strip():
        raise ValueError(f"chunker left out the end of {source_id}")
