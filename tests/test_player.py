from datetime import date

from crossword_engine.models import Puzzle
from crossword_engine.news import Article
from crossword_engine.player import PERSONAS, guess_sheet, play_all

from pathlib import Path

SAMPLE = Puzzle.model_validate_json(
    (Path(__file__).parents[1] / "PS" / "sample_puzzle.json").read_text(encoding="utf-8")
)
NEWS = [
    Article(id=t, title=f"{t} title", url="https://x", published_date=date(2026, 12, 30), topic=t, body=f"{t} body")
    for t in ("sports", "entertainment", "current_affairs")
]


class FakeLLM:
    """Knows some answers, is equally sure of everything, and records what it was shown."""

    def __init__(self, known, other=""):
        self.known, self.other, self.seen = known, other, []

    def ask(self, model, system, user, schema, **_):
        self.seen.append((system, user))
        ids = [line.split(":")[0] for line in user.splitlines()[1:]]
        return schema.model_validate(
            {i: {"story": "none of these", "guess": self.known.get(i, self.other), "confidence": 90 if i in self.known else 0} for i in ids}
        )


ANSWERS = {w.id: w.answer for w in SAMPLE.words}


def test_solves_what_it_knows():
    for play in play_all(SAMPLE, NEWS, FakeLLM(ANSWERS)):
        assert play.words_solved == 8 and not play.gave_up


def test_each_persona_gives_up_at_its_own_limit():
    for persona, play in zip(PERSONAS, play_all(SAMPLE, NEWS, FakeLLM({}))):
        assert play.gave_up and len(play.attempts) == persona.gives_up_after


def test_guesses_that_do_not_fit_are_left_blank():
    play = play_all(SAMPLE, NEWS, FakeLLM({i: "TOOLONGWORD" for i in ANSWERS}))[0]
    assert {a.guess for a in play.attempts} == {""}


def test_answers_and_unread_articles_are_never_shown():
    fake = FakeLLM({"2D": "WICKET"})
    play_all(SAMPLE, NEWS, fake)
    system, user = fake.seen[0]
    assert "sports body" in system and "entertainment title" in system
    assert "entertainment body" not in system and "current_affairs body" not in system
    for answer in ANSWERS.values():
        assert answer not in (system + user).upper().split()
    later = fake.seen[1][1]
    assert "2D" not in later and "_ C _ _ _" not in later
    assert "_ C _ _ _" not in user


def test_solved_words_give_crossing_letters():
    fake = FakeLLM({"1D": "TRAILER"})
    play_all(SAMPLE, NEWS, fake)
    assert "A _ _ _ _" in next(line for line in fake.seen[1][1].splitlines() if line.startswith("3A"))


def test_player_is_reminded_of_words_that_did_not_fit():
    fake = FakeLLM({}, other="NO")
    play_all(SAMPLE, NEWS, fake)
    assert "does not fit" not in fake.seen[0][1]
    assert "not NO, it does not fit" in fake.seen[1][1]


def test_every_open_clue_must_get_a_guess():
    schema = guess_sheet(["1D", "3A"], ["Big win"]).model_json_schema()
    assert schema["required"] == ["1D", "3A"] and schema["additionalProperties"] is False
