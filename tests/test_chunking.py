from __future__ import annotations

from itertools import pairwise

import pytest

from aidp.text import chunk_text, clean_text, split_sentences

PATTERNS = [r"^\s*page \d+( of \d+)?\s*$", r"^\s*this document contains forward-looking.*$"]


def test_clean_text_strips_markup_boilerplate_and_typography() -> None:
    lq, rq, nbsp = chr(0x201C), chr(0x201D), chr(0xA0)  # typographic quotes, no-break space
    raw = (
        "# Heading\n\nPage 3 of 10\n"
        f"<p>Revenue &amp; margin were {lq}strong{rq}</p>\n"
        "This document contains forward-looking statements.\n"
        f"Net{nbsp}income   rose."
    )
    out = clean_text(raw, PATTERNS)
    assert "Page 3" not in out and "forward-looking" not in out and "<p>" not in out
    assert 'Revenue & margin were "strong"' in out
    assert "Net income rose." in out
    assert out.startswith("Heading")


def test_split_sentences_turns_headings_into_sentences() -> None:
    assert split_sentences("ANNUAL REPORT\n\nFirst point. Second point!") == [
        "ANNUAL REPORT.",
        "First point.",
        "Second point!",
    ]


def _text(n_sentences: int, words_per_sentence: int = 10) -> str:
    return " ".join(
        f"Start{s} " + " ".join(f"w{s}_{i}" for i in range(words_per_sentence - 2)) + f" end{s}."
        for s in range(n_sentences)
    )


def test_chunks_respect_size_and_cover_all_sentences() -> None:
    chunks = chunk_text(_text(20), chunk_size=50, overlap=10)
    assert all(len(c.split()) <= 50 for c in chunks)
    joined = " ".join(chunks)
    assert all(f"end{s}." in joined for s in range(20))


def test_consecutive_chunks_overlap() -> None:
    chunks = chunk_text(_text(20), chunk_size=50, overlap=10)
    for prev, nxt in pairwise(chunks):
        last_sentence = " ".join(prev.split()[-10:])
        assert nxt.startswith(last_sentence)


def test_zero_overlap_has_no_repeats() -> None:
    chunks = chunk_text(_text(10), chunk_size=30, overlap=0)
    words = [w for c in chunks for w in c.split()]
    assert len(words) == len(set(words)) == 100


def test_long_sentence_is_split_on_words() -> None:
    chunks = chunk_text(" ".join(f"x{i}" for i in range(250)) + ".", chunk_size=100, overlap=0)
    assert [len(c.split()) for c in chunks] == [100, 100, 50]


def test_short_text_single_chunk_and_min_words() -> None:
    assert chunk_text("Tiny.", chunk_size=50, overlap=5, min_words=8) == ["Tiny."]
    assert chunk_text("", chunk_size=50, overlap=5) == []


def test_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_text("a b c.", chunk_size=10, overlap=10)


def test_pipeline_chunks_carry_metadata(run_result, cfg) -> None:  # type: ignore[no-untyped-def]
    from aidp.pipeline import build_chunks

    docs = run_result.curated["documents"]
    records = build_chunks(docs, run_result.curated["companies"], cfg, "test-run")
    assert records and len({r.chunk_id for r in records}) == len(records)
    meta = records[0].metadata
    assert {"company_id", "ticker", "sector", "doc_type", "date", "title", "run_id"} <= set(meta)
    assert all(len(r.text.split()) <= cfg.chunking.chunk_size for r in records)
