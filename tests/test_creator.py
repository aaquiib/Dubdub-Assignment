import json
from collections import Counter
from datetime import date

import pytest

from crossword_engine import engine
from crossword_engine.creator import Clue, Clues, Idea, Ideas, Problem, Review, _clue_problem, _is_abbreviation, _is_half_a_name, create_puzzle, find_words, lay_out
from crossword_engine.learner import Beliefs, CreatorState, Lesson, make_plans
from crossword_engine.models import official_errors
from crossword_engine.news import Article

from test_grid import POOL

DAY = date(2026, 12, 30)


def article(topic, n, words):
    head, *rest = words
    return Article(
        id=f"{topic}/{n}", title=f"Big {head.title()} surprise", url=f"https://x/{topic}/{n}", published_date=DAY,
        topic=topic, body=" ".join(f"Then the {w.title()} arrived." for w in [head, *rest]),
    )


NEWS = [article(t, n, words[n::3]) for t, words in POOL.items() for n in range(3)]


class FakeLLM:
    """Proposes every word, writes harmless clues, and plays knowing only headline words."""

    def __init__(self):
        self.reviews = self.prompts = 0
        self.systems = []

    def ask(self, model, system, user, schema, **_):
        self.systems.append(system)
        if schema is Ideas:
            out, number = [], 0
            for line in user.splitlines():
                if line.startswith("ARTICLE"):
                    number = int(line.split()[1])
                elif line.startswith("Then"):
                    out += [Idea(article=number, answer=s.split()[2], familiar=4, interest=3) for s in line.split(". ")]
            return Ideas(ideas=[*out, Idea(article=1, answer="INVENTED", familiar=5, interest=5), Idea(article=99, answer="MEDAL", familiar=5, interest=5)])
        if schema is Clues:
            answers = [line.split(" (")[0] for line in user.splitlines() if " (directness" in line]
            return Clues(clues=[Clue(answer=a, clue=f"Quirky hint number {i}") for i, a in enumerate(answers)])
        if schema is Review:
            self.reviews += 1
            first = user.split(" (")[0]
            return Review(problems=[Problem(answer=first, problem="dull")] if self.reviews == 1 else [])
        if schema is Lesson:
            return Lesson(diagnosis="Nobody had a clue.", rules=["Name the place involved."])
        blank = {"story": "none of these", "guess": "", "confidence": 0}
        return schema.model_validate({line.split(":")[0]: blank for line in user.splitlines()[1:]})


def test_only_words_really_in_the_article_are_used():
    words = {w.answer: w for w in find_words(NEWS, FakeLLM())}
    assert "INVENTED" not in words
    assert words["WICKET"].kind == "headline" and words["ARSENAL"].kind == "body" or words["MEDAL"].kind == "headline"
    for w in words.values():
        assert w.answer in w.evidence.upper()


def test_half_names_are_recognised():
    a = article("sports", 0, ["X"]).model_copy(
        update={"title": "South Africa beat England", "body": "Joe Root led England. Real Madrid, in South Africa, watched."}
    )
    half = [w for w in ("SOUTH", "AFRICA", "ENGLAND", "ROOT", "JOE", "MADRID") if _is_half_a_name(w, a)]
    assert half == ["SOUTH", "JOE"]


def test_abbreviations_are_recognised():
    a = article("sports", 0, ["X"]).model_copy(update={"title": "MPs on the BBC", "body": "Nvidia and League MPs met."})
    assert [w for w in ("MPS", "BBC", "NVIDIA", "LEAGUE") if _is_abbreviation(w, a)] == ["MPS", "BBC"]


class StubbornLLM(FakeLLM):
    """Can never write a legal clue for some words."""

    def __init__(self, impossible):
        super().__init__()
        self.impossible = impossible

    def ask(self, model, system, user, schema, **kwargs):
        answer = super().ask(model, system, user, schema, **kwargs)
        if schema is Clues:
            for c in answer.clues:
                if c.answer in self.impossible:
                    c.clue = f"It is {c.answer}"
        return answer


def test_words_without_a_legal_clue_are_replaced():
    first = {w.answer for w in create_puzzle("t", NEWS, CreatorState(), FakeLLM()).puzzle.words}
    impossible = set(sorted(first)[:2])
    draft = create_puzzle("t", NEWS, CreatorState(), StubbornLLM(impossible))
    assert not impossible & {w.answer for w in draft.puzzle.words}
    assert len(draft.puzzle.words) == 8


def test_a_grid_is_found_when_headline_words_are_scarce():
    # The creator wants only headline words, but this day has few that cross.
    words = find_words(NEWS, FakeLLM())
    beliefs = Beliefs({"own_headline": 0.5, "other_headline": 0.5, "own_body": -2.0, "other_body": -3.0})
    plans = make_plans(beliefs, Counter(f"{w.article.topic}/{w.kind}" for w in words))
    layout, _ = lay_out(words, plans)
    assert len(layout.words) == 8


def test_puzzle_is_valid_and_sourced():
    draft = create_puzzle("t", NEWS, CreatorState(), FakeLLM())
    draft.puzzle.plays = engine.play_all(draft.puzzle, NEWS, FakeLLM())
    assert official_errors(draft.puzzle) == []
    urls = {a.url: a for a in NEWS}
    for w in draft.puzzle.words:
        assert w.answer in urls[w.source.url].body.upper()
    assert draft.notes == []


@pytest.mark.parametrize(
    ("clue", "problem"),
    [
        ("Ball game event", ""),
        ("Two wickets fell", "contains the answer"),
        ("A new lbwic ket", "contains the answer"),
        ("It beat the budgets", "gives away the answer BUDGET"),
        ("", "no clue"),
        ("word " * 20, "longer than"),
    ],
)
def test_clue_rules(clue, problem):
    found = _clue_problem("WICKET", clue, ["WICKET", "BUDGET"])
    assert problem in found and bool(problem) == bool(found)


def test_learning_loop_carries_lessons_forward(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "LEARN_DIR", tmp_path)
    monkeypatch.setattr(engine, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(engine, "get_news", lambda day: NEWS)
    fake = FakeLLM()
    state = engine.learn([DAY, DAY], fake)
    assert state.version == 2 and len(state.observations) == 2 * 8 * 3
    log = json.loads((tmp_path / "improvement_log.json").read_text(encoding="utf-8"))
    assert [e["round"] for e in log] == [1, 2]
    assert "new rule: Name the place involved." in log[0]["changes"]
    assert any("Name the place involved." in s and "write clues" in s for s in fake.systems)
