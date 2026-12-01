from __future__ import annotations

import time

import app.semantic.keywords as keywords
from app.semantic.keywords import (
    shared_keyword_evidence,
    shared_keywords,
    tokenize,
)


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

def test_four_hundred_thousand_characters_are_truncated_and_fast() -> None:
    huge = "产业空间运营" * 70000
    started = time.perf_counter()
    evidence = shared_keyword_evidence(huge, "产业空间运营")
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0
    assert evidence.text_truncated is True
    assert evidence.original_chars == len(huge)
    assert len(evidence.keywords) <= 3


def test_emoji_and_zero_width_text_is_safe() -> None:
    noisy = "😀\u200d🚀\u200b" * 100
    evidence = shared_keyword_evidence(noisy, noisy)
    assert evidence.keywords == ()
    assert evidence.text_truncated is False
    assert evidence.truncated_bigrams is False


def test_short_text_is_not_truncated_and_keywords_are_unchanged() -> None:
    evidence = shared_keyword_evidence("产业空间运营 企业服务", "产业空间运营 资源对接")
    assert evidence.text_truncated is False
    assert evidence.truncated_bigrams is False
    assert evidence.original_chars == len("产业空间运营 企业服务")
    assert evidence.keywords == ("业空", "产业", "空间")


def test_bigram_cap_keeps_the_first_ordered_values(monkeypatch) -> None:
    monkeypatch.setattr(keywords, "MAX_BIGRAMS", 10)
    text = "".join(chr(0x4E00 + index) for index in range(200))
    evidence = shared_keyword_evidence(text, text)
    assert evidence.truncated_bigrams is True
    assert len(tokenize(text)) == 10
    assert len(evidence.keywords) <= 3
