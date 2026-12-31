import importlib.util
from collections import Counter
from pathlib import Path

import pytest

from crossword_engine.grid import SIZE, WORDS, Candidate, build_layout

CHECKER = Path(__file__).parents[1] / "PS" / "check_puzzle.py"
spec = importlib.util.spec_from_file_location("check_puzzle", CHECKER)
check_puzzle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_puzzle)

POOL = {
    "sports": ["WICKET", "MEDAL", "STRIKER", "INNINGS", "REFEREE", "ARSENAL", "OLYMPICS"],
    "entertainment": ["TRAILER", "ALBUM", "ACTOR", "SINGER", "NETFLIX", "OSCARS", "SEQUEL"],
    "current_affairs": ["BUDGET", "MERGER", "TARIFF", "SENATE", "ELECTION", "INFLATION", "TREATY"],
}
CANDIDATES = [Candidate(w, group=g) for g, words in POOL.items() for w in words]


def official_errors(layout):
    """Run dubdub's own checker on a layout, with placeholder clues and plays."""
    day = "2026-12-30"
    source = {"title": "t", "url": "https://example.com", "published_date": day}
    return check_puzzle.check(
        {
            "puzzle_id": "test",
            "news_date": day,
            "grid": layout.grid,
            "words": [
                {**vars(w), "clue": "-", "topic": "other", "source": source} for w in layout.words
            ],
            "plays": [
                {"persona": p, "attempts": [], "gave_up": False, "words_solved": 0}
                for p in check_puzzle.LIMIT
            ],
        }
    )


@pytest.mark.parametrize("seed", range(25))
def test_layouts_pass_the_official_checker(seed):
    layout = build_layout(CANDIDATES, seed=seed, tries=20)
    assert layout is not None
    assert official_errors(layout) == []


def test_quotas_are_respected():
    quotas = {"sports": 3, "entertainment": 3, "current_affairs": 2}
    layout = build_layout(CANDIDATES, quotas=quotas)
    group = {c.answer: c.group for c in CANDIDATES}
    assert Counter(group[w.answer] for w in layout.words) == quotas
    assert official_errors(layout) == []


def test_same_seed_gives_same_layout():
    assert build_layout(CANDIDATES, seed=7, tries=20) == build_layout(CANDIDATES, seed=7, tries=20)


def test_higher_scored_words_are_preferred():
    wanted = {"WICKET", "ALBUM", "TARIFF"}
    boosted = [Candidate(c.answer, 5.0 if c.answer in wanted else 1.0) for c in CANDIDATES]
    assert wanted <= {w.answer for w in build_layout(boosted).words}


def test_returns_none_when_words_cannot_connect():
    # No two of these share a letter, so nothing can cross.
    words = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"]
    assert build_layout([Candidate(w) for w in words], tries=5) is None


@pytest.mark.parametrize("answer", ["AB", "wicket", "TWO WORDS", "A" * (SIZE + 1)])
def test_unusable_answers_are_rejected(answer):
    with pytest.raises(ValueError):
        build_layout([Candidate(answer)])


def test_quotas_must_add_up():
    with pytest.raises(ValueError):
        build_layout(CANDIDATES, quotas={"sports": WORDS - 1})
