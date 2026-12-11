import numpy as np

from droneops.corpus import load_corpus
from droneops.search import BM25, HashEmbedder, Index, rrf, tokenize


def test_tokenize_keeps_section_numbers_and_expands():
    assert "107.51" in tokenize("see 107.51 now")
    assert "unmanned" in tokenize("drone height", expand=True)
    assert "altitude" in tokenize("drone height", expand=True)


def test_bm25_prefers_matching_doc():
    bm = BM25(["cats sit on mats", "drones fly at 400 feet", "night lighting rules"])
    assert int(np.argmax(bm.scores("how high can drones fly 400"))) == 1


def test_rrf_merges_rankings():
    assert rrf([[1, 2, 3], [3, 1, 2]])[0] == 1
    assert set(rrf([[1], [2]])) == {1, 2}


def test_index_search_finds_rules(tmp_path):
    idx = Index.build(load_corpus(), HashEmbedder())
    hits = idx.search("anti-collision lighting night civil twilight", k=5, mode="bm25")
    assert hits[0].chunk.source_id == "14 CFR 107.29"
    emb = HashEmbedder()
    for mode in ("dense", "hybrid"):
        assert len(idx.search("Remote ID broadcast module", k=4, mode=mode, embedder=emb)) == 4
    idx.save(tmp_path)
    again = Index.load(tmp_path)
    assert len(again.chunks) == len(idx.chunks) and again.vectors.shape == idx.vectors.shape
    assert again.embed_model == "hash-256"


def test_dense_without_vectors_raises():
    import pytest
    idx = Index.build(load_corpus()[:5])
    with pytest.raises(ValueError):
        idx.search("x", mode="dense", embedder=HashEmbedder())
    assert idx.search("altitude", mode="hybrid", embedder=HashEmbedder()) is not None  # falls back to BM25
