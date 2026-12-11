from droneops.corpus import _md_sections, _split_paragraphs, load_corpus


def test_corpus_loads_all_sources():
    chunks = load_corpus()
    kinds = {c.kind for c in chunks}
    assert kinds == {"regulation", "statute", "project"}
    ids = {c.source_id for c in chunks}
    for must in ["14 CFR 107.51", "14 CFR 89.115", "49 U.S.C. 44809(a)", "drone-tracker README"]:
        assert must in ids
    assert all(len(c.text) <= 1600 for c in chunks)


def test_altitude_rule_text_is_intact():
    c = [c for c in load_corpus() if c.source_id == "14 CFR 107.51"]
    assert "400 feet above ground level" in " ".join(x.text for x in c)


def test_split_paragraphs_respects_limit():
    text = "\n".join(f"({i}) " + "word " * 60 for i in range(30))
    pieces = _split_paragraphs(text, 500)
    assert len(pieces) > 1 and all(len(p) <= 500 for p in pieces)
    assert "".join(pieces).replace("\n", "").count("word") == 30 * 60


def test_markdown_headings_ignore_code_comments():
    md = "# Title\nintro\n## Run\n```bash\n# not a heading\npython x.py\n```\n## Limits\nslow"
    heads = [h for h, _ in _md_sections(md)]
    assert heads == ["Title", "Title > Run", "Title > Limits"]
