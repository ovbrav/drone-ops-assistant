from droneops.answer import ABSTAIN, build_messages, is_abstain, parse_citations
from droneops.corpus import Chunk
from droneops.search import Hit


def _hits(n):
    return [Hit(Chunk(f"c{i}", f"src{i}", f"ref{i}", "t", "regulation", f"text {i}"), 0, i) for i in range(n)]


def test_parse_citations():
    assert parse_citations("A [1]. B [3, 2]. C [1] [9]", 3) == [1, 3, 2]
    assert parse_citations("range [1-3]", 4) == [1, 2, 3]
    assert parse_citations("none here", 3) == []


def test_abstain_detection():
    assert is_abstain(ABSTAIN)
    assert is_abstain("not in my sources")
    assert not is_abstain("The limit is 400 feet [1].")


def test_messages_number_sources_and_closed_book():
    msgs = build_messages("q?", _hits(2))
    assert "[1] ref0" in msgs[-1]["content"] and "[2] ref1" in msgs[-1]["content"]
    assert "ONLY the numbered sources" in msgs[0]["content"]
    closed = build_messages("q?", None)
    assert closed[-1]["content"] == "q?" and "Sources" not in closed[0]["content"]
