import pytest

from droneops.answer import ask
from droneops.corpus import load_corpus
from droneops.llm import LocalEmbedder, LocalLLM, ServerError, list_models, pick_model
from droneops.search import Index
from tests.fake_server import FakeServer


@pytest.fixture
def server():
    s = FakeServer()
    yield s
    s.close()


def test_pick_model():
    ms = ["qwen3-27b", "text-embedding-nomic-embed-text-v1.5"]
    assert pick_model(ms, None, embedding=False) == "qwen3-27b"
    assert pick_model(ms, None, embedding=True).startswith("text-embedding")
    assert pick_model(ms, "QWEN", embedding=False) == "qwen3-27b"
    with pytest.raises(ServerError):
        pick_model(ms, "llama", embedding=False)
    with pytest.raises(ServerError):
        pick_model(["x-embed"], None, embedding=False)


def test_streaming_chat_strips_think_and_counts(server):
    server.think = True
    seen = []
    res = LocalLLM("qwen-test-27b", base=server.base).chat([{"role": "user", "content": "hi"}], on_token=seen.append)
    assert res.text == "The limit is 400 feet [1]."
    assert "hmm" not in "".join(seen)
    assert res.completion_tokens and res.first_token_s is not None


def test_embedder_adds_nomic_prefix(server):
    emb = LocalEmbedder("text-embedding-nomic-embed-text-v1.5", base=server.base)
    v = emb.embed(["altitude"], "query")
    assert v.shape == (1, 64)
    assert server.requests[-1][1]["input"] == ["search_query: altitude"]


def test_list_models_and_unreachable(server):
    assert "qwen-test-27b" in list_models(server.base)
    with pytest.raises(ServerError):
        list_models("http://127.0.0.1:9/v1", timeout=1)


def test_ask_end_to_end(server):
    emb = LocalEmbedder("text-embedding-nomic-embed-text-v1.5", base=server.base)
    idx = Index.build(load_corpus(), emb)
    a = ask("How high can I fly?", idx, LocalLLM("qwen-test-27b", base=server.base), emb, k=4)
    assert a.cited == [1] and len(a.hits) == 4
    assert a.cited_source_ids == [a.hits[0].chunk.source_id]
    prompt = server.requests[-1][1]["messages"][-1]["content"]
    assert prompt.startswith("Sources:") and "Question: How high can I fly?" in prompt


def test_no_think_sends_both_switches(server):
    msgs = [{"role": "system", "content": "Answer from sources."}, {"role": "user", "content": "hi"}]
    LocalLLM("qwen-test-27b", base=server.base, no_think=True).chat(msgs)
    req = [r for p, r in server.requests if p.endswith("/chat/completions")][-1]
    assert req["messages"][0]["content"].endswith("/no_think")
    assert req["chat_template_kwargs"] == {"enable_thinking": False}
    assert msgs[0]["content"] == "Answer from sources."  # caller's messages untouched
