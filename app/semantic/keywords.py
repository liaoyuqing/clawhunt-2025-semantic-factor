"""Explainable keyword overlap for the factor evidence.

Tokenisation is deliberately small and dependency free: Latin/digit runs
of at least two characters become words, CJK runs become character bigrams
(a single-character run stays a unigram). Tokens are compared as whole
tokens, never as substrings, so "cat" does not match "category" and "ai"
does not match "said". Shared tokens are ranked by how often they occur in
the two texts together and then by token order, so the top three are
deterministic and always appear in both texts.

Input is bounded before tokenisation: the text is NFKC-normalised, then cut
to MAX_TEXT_CHARS (environment override SEM_MAX_TEXT_CHARS, 256..20000) and
the bigram stream to MAX_BIGRAMS unique values. Truncation is reported back
so the evidence can say that a long field was capped; the scoring semantics
and the stopword list are unchanged.
"""
from __future__ import annotations

import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

MAX_KEYWORDS = 3
DEFAULT_MAX_TEXT_CHARS = 4000
MIN_MAX_TEXT_CHARS = 256
MAX_MAX_TEXT_CHARS = 20000
MAX_BIGRAMS = 20000


def _read_max_text_chars() -> int:
    raw = os.environ.get("SEM_MAX_TEXT_CHARS")
    if raw is None or not raw.strip():
        return DEFAULT_MAX_TEXT_CHARS
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"SEM_MAX_TEXT_CHARS must be an integer, got {raw!r}"
        ) from exc
    if not MIN_MAX_TEXT_CHARS <= value <= MAX_MAX_TEXT_CHARS:
        raise ValueError(
            "SEM_MAX_TEXT_CHARS must be between "
            f"{MIN_MAX_TEXT_CHARS} and {MAX_MAX_TEXT_CHARS}, got {value}"
        )
    return value


MAX_TEXT_CHARS = _read_max_text_chars()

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


@dataclass(frozen=True)
class TokenizedText:
    """Tokens plus the bounded-input metadata for one text."""

    tokens: tuple[str, ...]
    text_truncated: bool
    original_chars: int
    truncated_bigrams: bool


@dataclass(frozen=True)
class KeywordEvidence:
    """Shared keywords and the truncation flags that explain them."""

    keywords: tuple[str, ...]
    text_truncated: bool = False
    original_chars: int = 0
    truncated_bigrams: bool = False


def tokenize_with_meta(text: str) -> TokenizedText:
    """Tokenise one text after NFKC normalisation and length caps."""
    source = str(text)
    original_chars = len(source)
    text_truncated = original_chars > MAX_TEXT_CHARS
    # Normalise only the bounded prefix so a huge field cannot turn NFKC
    # into an unbounded allocation; NFKC may expand a character, so the
    # normalised prefix is capped once more.
    prefix = source[:MAX_TEXT_CHARS] if text_truncated else source
    working = unicodedata.normalize("NFKC", prefix)[:MAX_TEXT_CHARS]
    lowered = working.casefold()

    raw_tokens: list[str] = []
    bigram_positions: list[bool] = []
    bigrams: list[str] = []
    for run in CJK_RUN.findall(lowered):
        if len(run) == 1:
            if run not in STOPWORDS:
                raw_tokens.append(run)
                bigram_positions.append(False)
            continue
        for index in range(len(run) - 1):
            gram = run[index:index + 2]
            if gram in STOPWORDS:
                continue
            raw_tokens.append(gram)
            bigram_positions.append(True)
            bigrams.append(gram)

    ordered_bigrams = tuple(dict.fromkeys(bigrams))
    truncated_bigrams = len(ordered_bigrams) > MAX_BIGRAMS
    if truncated_bigrams:
        kept = set(ordered_bigrams[:MAX_BIGRAMS])
        filtered_tokens: list[str] = []
        filtered_positions: list[bool] = []
        for token, is_bigram in zip(raw_tokens, bigram_positions):
            if is_bigram and token not in kept:
                continue
            filtered_tokens.append(token)
            filtered_positions.append(is_bigram)
        raw_tokens = filtered_tokens
        bigram_positions = filtered_positions

    for run in LATIN_RUN.findall(lowered):
        if run not in STOPWORDS:
            raw_tokens.append(run)
            bigram_positions.append(False)

    return TokenizedText(
        tokens=tuple(raw_tokens),
        text_truncated=text_truncated,
        original_chars=original_chars,
        truncated_bigrams=truncated_bigrams,
    )


def tokenize(text: str) -> list[str]:
    """Return tokens in text order (duplicates kept)."""
    return list(tokenize_with_meta(text).tokens)


def shared_keyword_evidence(
    left: str,
    right: str,
    limit: int = MAX_KEYWORDS,
) -> KeywordEvidence:
    """Top shared tokens with the input-bound flags for the evidence."""
    left_meta = tokenize_with_meta(left)
    right_meta = tokenize_with_meta(right)
    original_chars = max(left_meta.original_chars, right_meta.original_chars)
    if limit <= 0:
        return KeywordEvidence(
            keywords=(),
            text_truncated=left_meta.text_truncated or right_meta.text_truncated,
            original_chars=original_chars,
            truncated_bigrams=(
                left_meta.truncated_bigrams or right_meta.truncated_bigrams
            ),
        )

    left_counts = Counter(left_meta.tokens)
    right_counts = Counter(right_meta.tokens)
    shared = set(left_counts) & set(right_counts)
    keywords: tuple[str, ...] = ()
    if shared:
        # Whole-token overlap only: no substring matching. Ties are broken
        # by the token itself so the same evidence list is produced every run.
        ordered = sorted(
            shared,
            key=lambda token: (-(left_counts[token] + right_counts[token]), token),
        )
        keywords = tuple(ordered[:limit])
    return KeywordEvidence(
        keywords=keywords,
        text_truncated=left_meta.text_truncated or right_meta.text_truncated,
        original_chars=original_chars,
        truncated_bigrams=(
            left_meta.truncated_bigrams or right_meta.truncated_bigrams
        ),
    )


def shared_keywords(left: str, right: str, limit: int = MAX_KEYWORDS) -> tuple[str, ...]:
    """Top shared tokens, capped at limit (three by default)."""
    return shared_keyword_evidence(left, right, limit).keywords
