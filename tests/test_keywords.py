from __future__ import annotations

from app.semantic.keywords import shared_keywords, tokenize


def test_chinese_runs_become_character_bigrams() -> None:
    tokens = tokenize("产业园招商")
    assert tokens == ["产业", "业园", "园招", "招商"]


def test_latin_runs_become_words_and_short_tokens_are_dropped() -> None:
    tokens = tokenize("Semantic matching, a pipeline")
    assert "semantic" in tokens
    assert "matching" in tokens
    assert "pipeline" in tokens
    assert "a" not in tokens


def test_shared_keywords_are_limited_to_three() -> None:
    left = "产业空间运营 企业服务 资源对接 商机流转"
    right = "产业空间运营 企业服务 资源对接 商机流转"
    keywords = shared_keywords(left, right)
    assert len(keywords) == 3
    assert len(set(keywords)) == 3


def test_shared_keywords_only_contain_tokens_from_both_texts() -> None:
    left = "产业园招商 企业服务"
    right = "产业空间 企业服务 资源对接"
    keywords = shared_keywords(left, right)
    assert keywords
    for keyword in keywords:
        assert keyword in left.casefold()
        assert keyword in right.casefold()


def test_shared_keywords_rank_by_overlap() -> None:
    keywords = shared_keywords("semantic matching pipeline", "matching engine pipeline")
    assert set(keywords) == {"matching", "pipeline"}


def test_no_overlap_returns_an_empty_tuple() -> None:
    assert shared_keywords("产业空间", "semantic matching") == ()


def test_stopwords_do_not_become_keywords() -> None:
    assert shared_keywords("the and of", "the and of") == ()


def test_tokens_are_matched_whole_never_as_substrings() -> None:
    assert shared_keywords("cat", "category") == ()
    assert shared_keywords("AI", "said") == ()
    assert shared_keywords("ai semantic", "semantic ai") == ("ai", "semantic")


def test_single_character_chinese_run_stays_a_unigram() -> None:
    assert tokenize("园") == ["园"]
