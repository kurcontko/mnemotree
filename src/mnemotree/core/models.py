"""Small immutable contracts for source ingestion and evidence retrieval."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..errors import InvalidInput
from .temporal import annotate

MAX_IDENTIFIER_CHARS = 256
MAX_TOKEN_BUDGET = 117760


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Message(Record):
    content: str = Field(min_length=1)
    role: str = Field(default="user", min_length=1, max_length=100)
    id: str | None = Field(default=None, min_length=1, max_length=256)
    timestamp: datetime | None = None

    @field_validator("content", "role", "id")
    @classmethod
    def nonblank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("timestamp")
    @classmethod
    def aware_time(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("timestamp must include a timezone")
        # Relative dates refer to the speaker's calendar day, not the UTC day.
        return value


class EmbeddingSpec(Record):
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    dimensions: int = Field(gt=0, le=16384)

    @property
    def signature(self) -> str:
        return digest(self.model_dump())


class IngestReceipt(Record):
    # Receipts are stored and re-read on replay; a field added by a newer
    # version must not make an older one reject its own database.
    model_config = ConfigDict(frozen=True, extra="ignore")

    namespace: str
    request_id: str
    session_id: str
    source_ids: tuple[str, ...]
    chunk_count: int
    atom_count: int = 0
    replayed: bool = False


class Source(Record):
    namespace: str
    id: str
    request_id: str
    session_id: str
    position: int
    content: str
    role: str
    timestamp: datetime | None
    ingested_at: datetime
    # Assigned by the store at ingestion; ordering within the session.
    session_seq: int | None = None


class Chunk(Record):
    id: str
    source_id: str
    index: int
    start: int
    end: int
    text: str


class ChannelScore(Record):
    rank: int
    score: float


class Candidate(Record):
    chunk: Chunk
    fusion_score: float
    channels: dict[str, ChannelScore]
    rerank_score: float | None = None


class ContextSpan(Record):
    id: str
    source_id: str
    request_id: str
    session_id: str
    position: int
    seq: int | None
    # Messages before (<0) or after (>0) the anchor in session ingestion order.
    offset: int
    role: str
    timestamp: datetime | None
    start: int
    end: int
    text: str


class Evidence(Record):
    id: str
    source_id: str
    session_id: str
    role: str
    timestamp: datetime | None
    start: int
    end: int
    text: str
    score: float
    channels: dict[str, ChannelScore]
    rerank_score: float | None = None
    request_id: str | None = None
    position: int | None = None
    seq: int | None = None
    neighbors: tuple[ContextSpan, ...] = ()
    # Lower-ranked anchors from the same stretch of conversation, returned as
    # one item so a top_k cap counts passages rather than individual turns.
    merged: tuple[Evidence, ...] = ()

    def members(self) -> tuple[Evidence, ...]:
        return (self.model_copy(update={"merged": ()}), *self.merged)

    def spans(self) -> tuple[Evidence | ContextSpan, ...]:
        """This anchor followed by its neighboring context spans."""
        return (self, *self.neighbors)

    def source_ids(self) -> list[str]:
        return list(
            dict.fromkeys(
                source_id
                for member in self.members()
                for source_id in (member.source_id, *(n.source_id for n in member.neighbors))
            )
        )

    def render(self) -> str:
        """Plain transcript lines; dates and roles live in content for the reader.

        Identifiers and offsets stay in the trace: they cost answer tokens and
        give the answer model nothing to reason with. Overlapping spans of one
        message are joined, and "..." marks skipped messages within a block.
        """
        by_source: dict[str, list[Evidence | ContextSpan]] = {}
        for member in (self, *self.merged):
            for span in member.spans():
                by_source.setdefault(span.source_id, []).append(span)
        lines: list[tuple[tuple[int, int], int | None, str]] = []
        for spans in by_source.values():
            spans.sort(key=lambda span: (span.start, -span.end))
            joined: list[tuple[Evidence | ContextSpan, int, int, str]] = []
            for span in spans:
                if joined and span.start <= joined[-1][2]:
                    head, start, end, text = joined[-1]
                    if span.end > end:
                        joined[-1] = (head, start, span.end, text + span.text[end - span.start :])
                else:
                    joined.append((span, span.start, span.end, span.text))
            for head, start, _, text in joined:
                order = (head.seq if head.seq is not None else 0, start)
                lines.append((order, head.seq, render_line(head.timestamp, head.role, text)))
        lines.sort(key=lambda line: line[0])
        rendered: list[str] = []
        for index, (_, seq, line) in enumerate(lines):
            previous = lines[index - 1][1] if index else None
            if seq is not None and previous is not None and seq - previous > 1:
                rendered.append("...")
            rendered.append(line)
        return "\n".join(rendered)


def render_line(timestamp: datetime | None, role: str, text: str) -> str:
    # Equal instants in different zones print differently, so the offset is part of the key.
    offset = timestamp.utcoffset() if timestamp is not None else None
    return _render_line(timestamp, offset, role, text)


# Packing re-renders a block for every merge and neighbor it tries; the date notes are
# the costly part of a line, so each line is rendered once.
@lru_cache(maxsize=1 << 14)
def _render_line(
    timestamp: datetime | None, _offset: timedelta | None, role: str, text: str
) -> str:
    if timestamp is None:
        return f"{role}: {text}"
    # Weekday helps resolve "last Friday"; computed directly to stay locale-free.
    day = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")[timestamp.weekday()]
    offset = timestamp.isoformat(timespec="minutes")[16:]
    zone = "UTC" if offset == "+00:00" else f"UTC{offset}"
    return (
        f"[{timestamp:%Y-%m-%d} {day} {timestamp:%H:%M} {zone}] {role}: {annotate(text, timestamp)}"
    )


class SearchOptions(Record):
    representation: Literal["raw", "atoms", "combined"] = "raw"
    atom_weight: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    mode: Literal["lexical", "dense", "hybrid"] = "hybrid"
    # None returns every candidate that fits the budget.
    limit: int | None = Field(default=10, ge=1, le=100)
    candidate_limit: int = Field(default=100, ge=1, le=2000)
    # None packs without a token limit.
    token_budget: int | None = Field(default=8000, ge=0, le=MAX_TOKEN_BUDGET)
    # False returns the ranked candidates as they are, up to limit: no budget, duplicate
    # removal, context string or token counts. For callers that need the ranking itself.
    packing: bool = True
    neighbor_chunks: int = Field(default=0, ge=0, le=2)
    neighbor_messages: int = Field(default=0, ge=0, le=2)
    neighbor_chars: int = Field(default=1200, ge=1, le=12000)
    # Return anchors within reach of each other in one session as a single item.
    merge_blocks: bool = False
    # Order of the returned items: by relevance, or chronologically. Selection is
    # by relevance either way; "time" only changes how the reader sees them.
    order: Literal["rank", "time"] = "rank"
    rrf_k: int = Field(default=60, ge=1)
    lexical_weight: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    dense_weight: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    # Distinct query terms the keyword channels search for. Longer queries keep terms
    # from both ends of the question and of each option; raise it for long ones.
    lexical_terms: int = Field(default=64, ge=1, le=1024)
    # Keep at most this many fused candidates per source message: long assistant
    # turns otherwise occupy several candidate slots and several returned items.
    chunks_per_source: int | None = Field(default=None, ge=1)
    # Anchors of this role receive either a hard stable partition or a bounded
    # addition to their RRF score. A reranker runs after the bounded prior.
    role_first: str | None = None
    # Fixed additive score units, not a probability or accuracy guarantee. For
    # example, 0.002 adds exactly 0.002 to matching roles before reranking. The
    # finite (0, 1] bound validates configuration; even small values can reorder
    # close RRF scores, and values near 1 can dominate ordinary RRF scores.
    # None preserves the existing hard partition after reranking.
    role_boost: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)
    # Apply the role policy only when at least this share of the history's characters
    # is assistant text. Human/human chats can package both speakers in these roles.
    role_first_min_assistant_share: float | None = Field(default=None, ge=0, le=1)
    # Dense retrieval and reranking can exclude answer options while lexical retrieval
    # still uses their bounded terms.
    model_query_policy: Literal["combined", "question"] = "combined"
    # Use a deeper candidate pool when the user's history averages more than
    # deep_history_density chunks per message (long assistant turns crowd the pool).
    deep_candidate_limit: int | None = Field(default=None, ge=1, le=2000)
    deep_history_density: float = Field(default=2.0, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def enough_candidates(self) -> SearchOptions:
        if not self.packing and self.merge_blocks:
            raise ValueError("merge_blocks requires packing")
        if self.limit is None:
            pass  # every candidate, however deep the pool
        elif self.candidate_limit < self.limit:
            raise ValueError("candidate_limit must be at least limit")
        elif self.deep_candidate_limit is not None and self.deep_candidate_limit < self.limit:
            raise ValueError("deep_candidate_limit must be at least limit")
        if self.role_boost is not None and self.role_first is None:
            raise ValueError("role_boost requires role_first")
        return self


class SearchTrace(Record):
    mode: str
    candidates: tuple[Candidate, ...]
    atom_hits: tuple[dict[str, Any], ...] = ()
    context_candidates: tuple[ContextSpan, ...] = ()
    omitted_context_ids: tuple[str, ...] = ()
    channel_counts: dict[str, int]
    # Exact count of the joined context, including separators.
    packed_tokens: int
    # Sum of separately rendered blocks, as delivered by the AML service.
    evidence_tokens: int = 0
    tokenizer: str
    omitted_ids: tuple[str, ...]
    timings_ms: dict[str, float]
    # Pool size each channel actually used (after the history-density gate), and the
    # measured chunks per message when that gate was evaluated.
    candidate_limit: int = 0
    chunk_density: float | None = None
    # Counts use the configured local tokenizer, which may differ from the provider's.
    original_model_query_tokens: int = 0
    model_query_tokens: int = 0
    model_query_truncated: bool = False
    assistant_share: float | None = None
    role_first_applied: bool = False
    role_boost_applied: bool = False


class SearchResult(Record):
    evidence: tuple[Evidence, ...]
    context: str
    trace: SearchTrace
    # Full sources from the retrieval snapshot, in evidence order, including neighbors.
    # Python callers can inspect them; JSON responses do not duplicate unbounded source text.
    sources: tuple[Source, ...] = Field(default=(), exclude=True, repr=False)


def digest(value: object) -> str:
    serialized = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def identifier(value: object, name: str) -> str:
    """Return ``value`` if it is a usable namespace, request, session or user ID."""
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_IDENTIFIER_CHARS:
        raise InvalidInput(
            f"{name} must be a nonblank string of at most {MAX_IDENTIFIER_CHARS} characters"
        )
    return value


def scope(value: object) -> str:
    return identifier(value, "namespace")


# Atomic projections: optional derived search records cited back to source spans.


class ExtractorSpec(Record):
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    prompt_hash: str = Field(min_length=1)


class Passage(Record):
    id: str
    source_id: str
    start: int
    text: str
    role: str
    timestamp: datetime | None


class Citation(Record):
    passage_id: str
    quote: str = Field(min_length=1)


class AtomDraft(Record):
    text: str = Field(min_length=1, max_length=2000)
    citations: tuple[Citation, ...] = Field(min_length=1, max_length=16)

    @field_validator("text")
    @classmethod
    def nonblank(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("atom text must not be blank")
        return text


class SourceSpan(Record):
    source_id: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class Atom(Record):
    id: str
    text: str
    spans: tuple[SourceSpan, ...]
    extractor_signature: str


class AtomHit(Record):
    atom: Atom
    channel: str
    rank: int
    score: float
