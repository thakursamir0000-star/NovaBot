import pytest

from embeddings import HashingEmbedder
from tests.conftest import ROOT, FakeClient, FakeStream
from vector_store import InMemoryStore

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def test_app_loads_and_reindex_button_works(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # keep the app's ./chroma_db out of the repo
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.run()
    assert not app.exception

    # This button used to raise NameError: load_index was used before it was defined.
    reindex = next(b for b in app.button if "Re-index" in b.label)
    reindex.click().run()
    assert not app.exception


def button(app, key):
    return next(b for b in app.button if b.key == key)


@pytest.fixture
def offline_app(tmp_path, monkeypatch):
    """The app with a fake LLM, a hashing embedder and an in-memory store."""
    import embeddings
    import llm

    monkeypatch.chdir(tmp_path)
    client = FakeClient(lambda kwargs: FakeStream(["Every 90 days ", "[Source 1]."]) if kwargs.get("stream") else "x")
    monkeypatch.setattr(llm, "get_client", lambda: client)
    monkeypatch.setattr(embeddings, "get_embedder", HashingEmbedder)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.session_state["store"] = InMemoryStore()
    return app.run()


def test_sample_book_loads_in_one_click(offline_app):
    app = button(offline_app, "load_sample").click().run()
    assert not app.exception
    book = app.session_state["book"]
    assert book["title"] == "Orion Valley Research Station Handbook"
    assert max(c["end_page"] for c in book["index"].chunks) + 1 == 12
    keys = [b.key for b in app.button]
    assert "load_sample" not in keys
    assert sum(1 for k in keys if k and k.startswith("sample_question_")) == 3


def test_sample_question_is_answered_once(offline_app):
    app = button(offline_app, "load_sample").click().run()
    question = button(app, "sample_question_0").label
    button(app, "sample_question_0").click().run()
    app.run()  # a later rerun must not ask again
    assert not app.exception
    messages = app.session_state["messages"]
    assert [(m["role"], m["content"]) for m in messages] == [
        ("user", question), ("assistant", "Every 90 days [Source 1].")]
    assert any("90 days" in s["preview"] for s in messages[1]["sources"])
    assert not any((b.key or "").startswith("sample_question_") for b in app.button)


def test_sample_pdf_matches_the_evaluation_handbook():
    """The PDF must contain every evidence phrase, without joined letters such as U+FB01."""
    import json

    from ingest import extract_text_by_page

    pages = extract_text_by_page(str(ROOT / "sample_data" / "orion_valley_handbook.pdf"))
    text = " ".join(" ".join(pages.values() if isinstance(pages, dict) else pages).split())
    questions = [json.loads(line) for line in
                 (ROOT / "evaluation" / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = [q["id"] for q in questions if q.get("evidence") and " ".join(q["evidence"].split()) not in text]
    assert missing == []
    assert not any(0xFB00 <= ord(ch) <= 0xFB06 for ch in text)
