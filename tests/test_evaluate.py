from droneops.answer import Answer
from droneops.corpus import Chunk
from droneops.evaluate import facts_ok, load_questions, score_one, summarize
from droneops.search import Hit


def _ans(text, sources, cited):
    hits = [Hit(Chunk(f"{s}#0", s, s, "t", "regulation", "x"), 0, i) for i, s in enumerate(sources)]
    return Answer("q", text, hits, cited, seconds=1.0, first_token_s=0.2, tokens_per_s=30)


def test_question_file_is_valid():
    qs = load_questions(split="all")
    assert len(qs) >= 60 and len({q["id"] for q in qs}) == len(qs)
    assert {q["split"] for q in qs} == {"dev", "test"}
    for q in qs:
        assert q["answerable"] == bool(q["gold"]) == bool(q["facts"])


def test_facts_ok():
    assert facts_ok("It's 400 feet AGL", [[r"400\s*feet"]])
    assert not facts_ok("It's 500 feet", [[r"400\s*feet"]])
    assert facts_ok("87 knots", [[r"87 knots", r"100 mph"]])


def test_score_answerable_and_unanswerable():
    q = {"id": "a", "kind": "rules", "split": "test", "answerable": True, "gold": ["14 CFR 107.51"],
         "facts": [[r"400"]]}
    r = score_one(q, _ans("400 feet [1]", ["14 CFR 107.51", "14 CFR 107.29"], [1]), ["14 CFR 107.51"])
    assert r.correct and r.grounded and r.hit and r.cite_precision == 1.0
    r2 = score_one(q, _ans("400 feet [2]", ["14 CFR 107.51", "14 CFR 107.29"], [2]), ["14 CFR 107.29"])
    assert r2.correct and not r2.grounded and not r2.hit and r2.cite_precision == 0.0
    u = {"id": "u", "kind": "unanswerable", "split": "test", "answerable": False, "gold": [], "facts": []}
    assert score_one(u, _ans("Not in my sources.", [], []), []).correct
    assert not score_one(u, _ans("It costs $5.", [], []), []).correct
    s = summarize([r, r2, score_one(u, _ans("Not in my sources.", [], []), [])])
    assert s["correct"] == 100.0 and s["grounded"] == 50.0 and s["abstain_accuracy"] == 100.0
