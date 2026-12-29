"""Uncapped and unpacked results, and the configurable keyword term limit."""

import pytest

from mnemotree import EvidenceEngine, Message, SearchOptions
from mnemotree.core.models import SearchOptions as Options
from mnemotree.storage.lexical import DEFAULT_QUERY_TERMS, MAX_QUERY_TERMS
from test_evidence_atoms import Embedder, Extractor, ingest


async def filled(path, count=150):
    memory = EvidenceEngine(path)
    await memory.add(
        "u",
        [Message(id=f"m{i}", content=f"orchid note {i} " + "pad " * 60) for i in range(count)],
        request_id="r",
        session_id="s",
    )
    return memory


async def test_none_lifts_the_item_and_token_caps(tmp_path):
    with await filled(tmp_path / "m.db") as memory:
        options = {"mode": "lexical", "candidate_limit": 150}
        capped = await memory.search("u", "orchid", options=SearchOptions(**options, limit=100))
        assert len(capped.evidence) <= 100 and capped.trace.omitted_ids
        result = await memory.search(
            "u", "orchid", options=SearchOptions(**options, limit=None, token_budget=None)
        )
        assert len(result.evidence) == 150 and not result.trace.omitted_ids
        assert result.trace.packed_tokens > 8000
        assert result.context.count("orchid note") == 150


async def test_unpacked_search_returns_the_ranking(tmp_path):
    with await filled(tmp_path / "m.db") as memory:
        options = {"mode": "lexical", "candidate_limit": 150, "packing": False}
        result = await memory.search("u", "orchid", options=SearchOptions(**options, limit=None))
        ranking = [item.chunk.id for item in result.trace.candidates]
        assert [item.id for item in result.evidence] == ranking and len(ranking) == 150
        assert (result.context, result.trace.packed_tokens, result.trace.evidence_tokens) == (
            "",
            0,
            0,
        )
        top = await memory.search("u", "orchid", options=SearchOptions(**options, limit=7))
        assert [item.id for item in top.evidence] == ranking[:7]
        timed = await memory.search(
            "u", "orchid", options=SearchOptions(**options, limit=7, order="time")
        )
        assert {item.id for item in timed.evidence} == set(ranking[:7])


def test_option_validation():
    assert Options(limit=None, candidate_limit=1).limit is None
    with pytest.raises(ValueError, match="candidate_limit"):
        Options(limit=10, candidate_limit=5)
    with pytest.raises(ValueError, match="deep_candidate_limit"):
        Options(deep_candidate_limit=5)
    with pytest.raises(ValueError, match="merge_blocks"):
        Options(packing=False, merge_blocks=True)
    for terms in (0, MAX_QUERY_TERMS + 1):
        with pytest.raises(ValueError):
            Options(lexical_terms=terms)
    assert Options().lexical_terms == DEFAULT_QUERY_TERMS
    assert Options(lexical_terms=MAX_QUERY_TERMS).lexical_terms == MAX_QUERY_TERMS


async def test_term_limit_reaches_raw_and_atom_search(tmp_path):
    # The one matching word sits mid-query, where the default limit drops it. FTS5 also
    # has to accept an expression at the hard maximum.
    def around(word):
        return " ".join([f"a{i}" for i in range(500)] + [word] + [f"b{i}" for i in range(500)])

    with EvidenceEngine(tmp_path / "m.db", extractor=Extractor(), embedder=Embedder()) as memory:
        await ingest(memory)
        for representation, word in (("raw", "doctor"), ("atoms", "physician")):
            for terms, found in ((DEFAULT_QUERY_TERMS, False), (MAX_QUERY_TERMS, True)):
                options = SearchOptions(
                    mode="lexical", representation=representation, lexical_terms=terms
                )
                result = await memory.search("u", around(word), options=options)
                assert bool(result.evidence) is found, (representation, terms)
