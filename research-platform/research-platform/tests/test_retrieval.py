from app.llm import parse_json
from app.retrieval import rrf, tokenize


def test_rrf_rewards_agreement_between_rankings():
    scores = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert scores["a"] > scores["c"] and scores["b"] > scores["d"]
    assert scores["a"] == scores["b"]  # symmetric ranks 1/2 vs 2/1


def test_rrf_item_in_both_beats_item_in_one():
    scores = rrf([["x", "y"], ["z", "x"]])
    assert max(scores, key=scores.get) == "x"


def test_tokenize_lowercases_and_splits():
    assert tokenize("Hello, World-2024!") == ["hello", "world", "2024"]


def test_parse_json_handles_code_fences():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"queries": ["x"]} done') == {"queries": ["x"]}
