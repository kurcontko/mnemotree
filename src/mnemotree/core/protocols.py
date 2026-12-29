"""Provider boundaries; no agent framework or legacy MemoryItem dependency."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

from .models import AtomDraft, Chunk, EmbeddingSpec, ExtractorSpec, Passage, Source

# Returns the (start, end) character spans of a text to index, in order.
Chunker = Callable[[str], Sequence[tuple[int, int]]]
# Returns the text to embed for a chunk of a source.
EmbeddingText = Callable[[Source, Chunk], str]


class Embedder(Protocol):
    @property
    def spec(self) -> EmbeddingSpec: ...

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...

    async def embed_query(self, text: str) -> Sequence[float]: ...


class Reranker(Protocol):
    async def score(self, query: str, texts: Sequence[str]) -> Sequence[float]: ...


class TokenCounter(Protocol):
    @property
    def signature(self) -> str: ...

    def count(self, text: str) -> int: ...


class Extractor(Protocol):
    @property
    def spec(self) -> ExtractorSpec: ...

    async def extract(self, passages: Sequence[Passage]) -> Sequence[AtomDraft]: ...
