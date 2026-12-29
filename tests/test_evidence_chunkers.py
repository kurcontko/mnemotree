"""Pluggable splitting, and embedding text that differs from the stored chunk."""

import random
from itertools import pairwise

import pytest

from mnemotree import EvidenceEngine, Message, SearchOptions
from mnemotree.core.models import EmbeddingSpec
from mnemotree.ingest.chunking import chunk_source, fixed_spans, sentence_spans


class Recorder:
    spec = EmbeddingSpec(provider="test", model="test", revision="1", dimensions=2)

    def __init__(self):
        self.seen = []

    async def embed_documents(self, texts):
        self.seen.extend(texts)
        return [[1, 0] for _ in texts]

    async def embed_query(self, text):
        return [1, 0]


def test_sentence_spans_end_at_sentences():
    text = " ".join(f"This is sentence number {i}." for i in range(200))
    spans = sentence_spans(text, size=300, overlap=60)
    assert len(spans) > 5
    for start, end in spans:
        assert text[start:].startswith("This") and text[start:end].rstrip().endswith(".")
        assert end - start <= 300
    # Consecutive chunks still share a sentence.
    assert all(b[0] < a[1] for a, b in pairwise(spans))


@pytest.mark.parametrize("seed", range(20))
def test_sentence_spans_lose_nothing_and_always_advance(seed):
    rng = random.Random(seed)
    text = "".join(rng.choice("ab  .!?\n。华") for _ in range(rng.randint(0, 4000)))
    size = rng.randint(1, 300)
    spans = sentence_spans(text, size=size, overlap=rng.randrange(size))
    assert all(0 < end - start <= size for start, end in spans)
    assert all(a[0] < b[0] <= a[1] for a, b in pairwise(spans))
    assert (spans[0][0], spans[-1][1]) == (0, len(text)) if text else spans == []


def test_text_without_sentences_is_cut_at_fixed_positions():
    text = "x" * 5000
    assert sentence_spans(text) == fixed_spans(text, size=1200, overlap=200)


@pytest.mark.parametrize(
    "spans",
    [[(0, 3)], [(4, 11)], [(0, 4), (7, 11)], [(0, 99)], [(5, 5)], [(0, 11), (0, 11)], []],
    ids=["no-end", "no-start", "gap", "too-long", "empty", "repeated", "none"],
)
def test_bad_spans_are_refused(spans):
    with pytest.raises(ValueError, match="chunker"):
        chunk_source("s", "hello world", size=1, overlap=0, chunker=lambda text: spans)


async def test_engine_uses_the_chunker_and_embedding_text(tmp_path):
    embedder = Recorder()
    text = "Orchids need light. Ferns need shade."
    with EvidenceEngine(
        tmp_path / "m.db",
        embedder=embedder,
        chunker=lambda text: [(0, 19), (20, len(text))],
        embedding_text=lambda source, chunk: f"{source.id}: {chunk.text}",
    ) as memory:
        messages = [Message(id="plants", content=text)]
        await memory.add("u", messages, request_id="r", session_id="s")
        assert embedder.seen == ["plants: Orchids need light.", "plants: Ferns need shade."]
        result = await memory.search("u", "ferns", options=SearchOptions(mode="lexical"))
        assert [item.text for item in result.evidence] == ["Ferns need shade."]
        # The embedding text is not searchable by keyword.
        assert not (
            await memory.search("u", "plants", options=SearchOptions(mode="lexical"))
        ).evidence
