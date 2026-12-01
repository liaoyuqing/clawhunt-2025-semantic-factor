"""Explainable keyword overlap for the factor evidence.

Tokenisation is deliberately small and dependency free: Latin/digit runs
of at least two characters become words, CJK runs become character bigrams
(a single-character run stays a unigram). Tokens are compared as whole
tokens, never as substrings, so "cat" does not match "category" and "ai"
does not match "said". Shared tokens are ranked by how often they occur in
the two texts together and then by token order, so the top three are
deterministic and always appear in both texts.
"""
from __future__ import annotations

import re
from collections import Counter

MAX_KEYWORDS = 3

CJK_RUN = re.compile("[\u4e00-\u9fff]+")
LATIN_RUN = re.compile(r"[a-z0-9]{2,}")

STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "into", "our",
        "your", "are", "was", "were", "has", "have", "had", "not", "but",
        "of", "to", "in", "on", "at", "by", "is", "be", "or", "as", "an",
        "it", "its", "we", "you", "they", "will", "can", "all", "any",
        "的", "了", "和", "与", "及", "或", "在", "是", "有", "我们", "你们",
    }
)


def tokenize(text: str) -> list[str]:
    """Return tokens in text order (duplicates kept)."""
    lowered = str(text).casefold()
    tokens: list[str] = []
    for run in CJK_RUN.findall(lowered):
        if len(run) == 1:
            if run not in STOPWORDS:
                tokens.append(run)
            continue
        tokens.extend(
            run[index:index + 2]
            for index in range(len(run) - 1)
            if run[index:index + 2] not in STOPWORDS
        )
    for run in LATIN_RUN.findall(lowered):
        if run not in STOPWORDS:
            tokens.append(run)
    return tokens


def shared_keywords(left: str, right: str, limit: int = MAX_KEYWORDS) -> tuple[str, ...]:
    """Top shared tokens, capped at limit (three by default)."""
    if limit <= 0:
        return ()
    left_counts = Counter(tokenize(left))
    right_counts = Counter(tokenize(right))
    shared = set(left_counts) & set(right_counts)
    if not shared:
        return ()

    # Whole-token overlap only: no substring matching. Ties are broken by
    # the token itself so the same evidence list is produced every run.
    ordered = sorted(
        shared,
        key=lambda token: (-(left_counts[token] + right_counts[token]), token),
    )
    return tuple(ordered[:limit])
