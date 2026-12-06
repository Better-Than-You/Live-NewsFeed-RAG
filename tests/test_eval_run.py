"""Tests for newsrag.evaluation.run: dataset loading, run_eval ranks/metrics, retriever registry."""

import json

import pytest

import newsrag.evaluation.run as run_mod
from newsrag.evaluation.run import _load_dataset, run_eval
from newsrag.index.store import upsert_chunks
from newsrag.models import Chunk, RetrievedChunk

URL_A = "https://www.cbc.ca/news/a"
URL_B = "https://www.cbc.ca/news/b"
URL_C = "https://www.cbc.ca/news/c"
URL_MISSING = "https://www.cbc.ca/news/not-indexed"


def make_chunk(chunk_id: str, url: str, text: str, chunk_index: int = 0) -> Chunk:
    return Chunk(
        id=chunk_id,
        text=text,
        url=url,
        title="Title",
        published="2026-12-01T10:00:00Z",
        source="www.cbc.ca",
        chunk_index=chunk_index,
    )


def make_hit(chunk_id: str, url: str) -> RetrievedChunk:
    return RetrievedChunk(
        id=chunk_id,
        text="text",
        url=url,
        title="Title",
        published="2026-12-01T10:00:00Z",
        source="www.cbc.ca",
        chunk_index=0,
        score=0.5,
    )


def write_dataset(path, rows: list[dict]) -> str:
    """Write rows as JSONL to path and return its string form."""
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(path)


@pytest.fixture
def indexed_collection(collection):
    """Collection holding chunks for URL_A and URL_B only (URL_MISSING is never indexed)."""
    upsert_chunks(
        collection,
        [
            make_chunk("a0", URL_A, "Storm hits the coast overnight", 0),
            make_chunk("a1", URL_A, "Power outages reported in the region", 1),
            make_chunk("b0", URL_B, "Central bank holds interest rates steady", 0),
            make_chunk("b1", URL_B, "Markets close higher after the announcement", 1),
        ],
    )
    return collection


@pytest.fixture
def fake_retriever(monkeypatch):
    """Register a fake retriever whose ranking is set per test via the returned holder dict."""
    holder: dict = {"hits": []}

    def _fake(collection, query, n):
        return list(holder["hits"])

    monkeypatch.setitem(run_mod.RETRIEVERS, "fake", _fake)
    return holder


# --- _load_dataset -----------------------------------------------------------


def test_load_dataset_reads_rows(tmp_path) -> None:
    path = write_dataset(
        tmp_path / "ds.jsonl",
        [
            {"id": "q1", "question": "Q one?", "relevant_urls": [URL_A]},
            {"id": "q2", "question": "Q two?", "relevant_urls": [URL_B]},
        ],
    )
    rows = _load_dataset(path)
    assert [r["id"] for r in rows] == ["q1", "q2"]
    assert rows[0]["relevant_urls"] == [URL_A]


def test_load_dataset_skips_blank_and_whitespace_lines(tmp_path) -> None:
    path = tmp_path / "ds.jsonl"
    line1 = json.dumps({"id": "q1", "question": "Q?", "relevant_urls": [URL_A]})
    line2 = json.dumps({"id": "q2", "question": "Q2?", "relevant_urls": [URL_B]})
    path.write_text(f"\n{line1}\n   \n\t\n{line2}\n\n", encoding="utf-8")
    rows = _load_dataset(str(path))
    assert [r["id"] for r in rows] == ["q1", "q2"]


def test_load_dataset_empty_file_returns_empty_list(tmp_path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    assert _load_dataset(str(path)) == []


def test_load_dataset_malformed_json_raises(tmp_path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": "q1", "question": \n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        _load_dataset(str(path))


# --- run_eval with the real vector retriever -------------------------------


def test_run_eval_result_shape(tmp_path, indexed_collection) -> None:
    path = write_dataset(
        tmp_path / "ds.jsonl",
        [
            {"id": "q1", "question": "storm coast", "relevant_urls": [URL_A]},
            {"id": "q2", "question": "interest rates", "relevant_urls": [URL_B]},
        ],
    )
    result = run_eval(path, indexed_collection, fetch_n=10)

    assert set(result) == {"summary", "per_question", "by_kind"}
    assert result["summary"]["n"] == 2
    assert [q["id"] for q in result["per_question"]] == ["q1", "q2"]
    for q in result["per_question"]:
        assert {"id", "question", "rank_of_first_relevant", "hit@1", "hit@3", "hit@5", "rr"} <= set(q)
        rank = q["rank_of_first_relevant"]
        assert rank is None or isinstance(rank, int)


def test_run_eval_relevant_url_in_collection_gets_a_rank(tmp_path, indexed_collection) -> None:
    path = write_dataset(
        tmp_path / "ds.jsonl",
        [{"id": "q1", "question": "storm coast", "relevant_urls": [URL_A]}],
    )
    result = run_eval(path, indexed_collection, fetch_n=10)
    q = result["per_question"][0]
    assert isinstance(q["rank_of_first_relevant"], int)
    assert q["rank_of_first_relevant"] >= 1
    assert q["rr"] == pytest.approx(1.0 / q["rank_of_first_relevant"])


def test_run_eval_url_not_in_collection_has_no_rank(tmp_path, indexed_collection) -> None:
    path = write_dataset(
        tmp_path / "ds.jsonl",
        [{"id": "q1", "question": "storm coast", "relevant_urls": [URL_MISSING]}],
    )
    result = run_eval(path, indexed_collection, fetch_n=10)
    q = result["per_question"][0]
    assert q["rank_of_first_relevant"] is None
    assert q["hit@5"] == 0.0
    assert q["rr"] == 0.0


def test_run_eval_empty_dataset_returns_zero_summary(tmp_path, indexed_collection) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("\n\n", encoding="utf-8")
    result = run_eval(str(path), indexed_collection)
    assert result["per_question"] == []
    assert result["summary"] == {"n": 0, "hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "mrr": 0.0}


def test_run_eval_empty_collection_yields_no_rank(tmp_path, collection) -> None:
    path = write_dataset(
        tmp_path / "ds.jsonl",
        [{"id": "q1", "question": "anything", "relevant_urls": [URL_A]}],
    )
    result = run_eval(path, collection, fetch_n=10)
    assert result["per_question"][0]["rank_of_first_relevant"] is None


# --- run_eval with a fake retriever (exact ranks) --------------------------


def test_fake_retriever_relevant_at_position_two(tmp_path, fake_retriever) -> None:
    fake_retriever["hits"] = [make_hit("c1", URL_A), make_hit("c2", URL_B), make_hit("c3", URL_C)]
    path = write_dataset(
        tmp_path / "ds.jsonl",
        [{"id": "q1", "question": "Q?", "relevant_urls": [URL_B]}],
    )
    result = run_eval(path, None, retriever_name="fake", fetch_n=5)
    q = result["per_question"][0]
    assert q["rank_of_first_relevant"] == 2
    assert q["rr"] == 0.5
    assert q["hit@1"] == 0.0
    assert q["hit@3"] == 1.0
    assert q["hit@5"] == 1.0
    assert result["summary"]["mrr"] == 0.5


def test_fake_retriever_duplicate_chunks_collapse_before_ranking(tmp_path, fake_retriever) -> None:
    # Two chunks of URL_A precede URL_B; after dedupe URL_B is rank 2, not 3.
    fake_retriever["hits"] = [
        make_hit("a0", URL_A),
        make_hit("a1", URL_A),
        make_hit("b0", URL_B),
    ]
    path = write_dataset(
        tmp_path / "ds.jsonl",
        [{"id": "q1", "question": "Q?", "relevant_urls": [URL_B]}],
    )
    result = run_eval(path, None, retriever_name="fake", fetch_n=5)
    q = result["per_question"][0]
    assert q["rank_of_first_relevant"] == 2
    assert q["rr"] == 0.5


def test_fake_retriever_relevant_at_top_gets_full_scores(tmp_path, fake_retriever) -> None:
    fake_retriever["hits"] = [make_hit("a0", URL_A), make_hit("b0", URL_B)]
    path = write_dataset(
        tmp_path / "ds.jsonl",
        [{"id": "q1", "question": "Q?", "relevant_urls": [URL_A]}],
    )
    result = run_eval(path, None, retriever_name="fake", fetch_n=5)
    q = result["per_question"][0]
    assert q["rank_of_first_relevant"] == 1
    assert q["hit@1"] == 1.0
    assert q["rr"] == 1.0


def test_fake_retriever_no_relevant_in_results(tmp_path, fake_retriever) -> None:
    fake_retriever["hits"] = [make_hit("a0", URL_A), make_hit("b0", URL_B)]
    path = write_dataset(
        tmp_path / "ds.jsonl",
        [{"id": "q1", "question": "Q?", "relevant_urls": [URL_C]}],
    )
    result = run_eval(path, None, retriever_name="fake", fetch_n=5)
    q = result["per_question"][0]
    assert q["rank_of_first_relevant"] is None
    assert q["rr"] == 0.0
    assert q["hit@5"] == 0.0


# --- retriever registry ----------------------------------------------------


def test_unknown_retriever_name_raises_key_error(tmp_path) -> None:
    path = write_dataset(
        tmp_path / "ds.jsonl",
        [{"id": "q1", "question": "Q?", "relevant_urls": [URL_A]}],
    )
    with pytest.raises(KeyError):
        run_eval(path, None, retriever_name="does-not-exist")


def test_default_registry_contains_vector() -> None:
    assert "vector" in run_mod.RETRIEVERS


def test_default_registry_contains_bm25() -> None:
    assert "bm25" in run_mod.RETRIEVERS


def test_by_kind_groups_questions_and_defaults_unknown(tmp_path, fake_retriever) -> None:
    fake_retriever["hits"] = [make_hit("c1", URL_A), make_hit("c2", URL_B)]
    path = write_dataset(
        tmp_path / "ds.jsonl",
        [
            {"id": 1, "question": "a", "relevant_urls": [URL_A], "kind": "detail"},
            {"id": 2, "question": "b", "relevant_urls": [URL_B], "kind": "detail"},
            {"id": 3, "question": "c", "relevant_urls": [URL_C], "kind": "keyword"},
            {"id": 4, "question": "d", "relevant_urls": [URL_A]},
        ],
    )
    result = run_eval(path, None, retriever_name="fake", fetch_n=5)
    by_kind = result["by_kind"]
    assert set(by_kind) == {"detail", "keyword", "unknown"}
    assert by_kind["detail"]["n"] == 2
    assert by_kind["detail"]["mrr"] == 0.75  # ranks 1 and 2
    assert by_kind["keyword"]["hit@5"] == 0.0
    assert by_kind["unknown"]["n"] == 1
