"""Uncapped and unpacked results."""

import pytest

from mnemotree import EvidenceEngine, Message, SearchOptions
from mnemotree.core.models import SearchOptions as Options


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
