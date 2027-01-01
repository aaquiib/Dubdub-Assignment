"""The player: three fixed personas that solve a puzzle from what they have read.

The player never receives the answers. It gets clues, word lengths and crossing letters,
and a `check` function that only says whether a guess was right, like a crossword app.
It keeps nothing between puzzles.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, create_model

from .llm import Groq
from .models import Attempt, Play, Puzzle
from .news import Article

MODEL = "openai/gpt-oss-20b"
LOOKS = 2  # once for what it is sure of, once more with the crossing letters
SURE = 60  # confidence needed to write a word in before the last look


@dataclass(frozen=True)
class Persona:
    name: str
    topic: str
    gives_up_after: int
    description: str


PERSONAS = [
    Persona("sports_fan", "sports", 3, "a sports fan who follows cricket, football and other sports"),
    Persona("entertainment_fan", "entertainment", 4, "a fan of films, music and celebrities"),
    Persona("current_affairs_fan", "current_affairs", 6, "someone who follows politics, business and tech"),
]


@dataclass(frozen=True)
class OpenClue:
    """All the player is told about a word."""

    id: str
    clue: str
    cells: tuple[tuple[int, int], ...]


NO_STORY = "none of these"


def guess_sheet(ids: list[str], headlines: list[str]) -> type[BaseModel]:
    """An answer format with exactly one guess per open clue, keyed by clue number.

    Each guess starts by naming a headline the player saw. Left free, the model often just
    repeated the clue and then forgot what it had read.
    """
    strict = ConfigDict(extra="forbid")
    story = Literal[tuple([*dict.fromkeys(headlines), NO_STORY])]
    guess = create_model("Guess", __config__=strict, story=(story, ...), guess=(str, ...), confidence=(int, ...))
    return create_model("Guesses", __config__=strict, **{i: (guess, ...) for i in ids})


SYSTEM = """You are {description}, doing a small crossword about one day's news.
You are an ordinary reader, not an expert. This is everything you read that day.

{reading}

For each open clue, first pick the headline it is about, or "none of these". Then look for the answer among the
words you read on that story. If you only saw its headline, use the headline, everyday
knowledge and the crossing letters. Spell the word out to count its letters.
Guess one single word in capital letters, with exactly the right length and matching the letters
already shown. Leave the guess empty, with confidence 0, only if no word you can think of fits.
Confidence is 0 to 100: how sure you are that the guess is right."""


def play(
    clues: list[OpenClue],
    check: Callable[[str, str], bool],
    persona: Persona,
    news: list[Article],
    llm: Groq,
    sample: int = 0,
    reads_news: bool = True,
) -> Play:
    system = SYSTEM.format(
        description=persona.description,
        reading=_reading(persona, news) if reads_news else "(You did not read any news that day.)",
    )
    headlines = [a.title for a in news] if reads_news else []
    letters: dict[tuple[int, int], str] = {}
    still_open = {c.id: c for c in clues}
    misfits: dict[str, str] = {}  # last idea for each clue that did not fit the squares
    attempts: list[Attempt] = []
    solved = misses = 0

    for look in range(1, LOOKS + 1):
        last_look = look == LOOKS
        answer = llm.ask(
            MODEL, system, _open_clues(still_open.values(), letters, misfits),
            guess_sheet(list(still_open), headlines), max_tokens=3000, sample=sample,
        )
        guesses = {c: getattr(answer, c) for c in still_open}
        for clue in sorted(still_open.values(), key=lambda c: guesses[c.id].confidence, reverse=True):
            guess = guesses[clue.id]
            text = guess.guess.strip().upper()
            # A word that does not fit the squares is never written in.
            if text and not _fits(text, clue, letters):
                misfits[clue.id] = text
                text = ""
            if not last_look and (not text or guess.confidence < SURE):
                continue  # come back to it once there are more letters
            attempts.append(Attempt(word=clue.id, guess=text))
            del still_open[clue.id]
            if text and check(clue.id, text):
                solved, misses = solved + 1, 0
                letters.update(zip(clue.cells, text))
            else:
                misses += 1
                if misses == persona.gives_up_after:
                    return Play(persona=persona.name, attempts=attempts, gave_up=True, words_solved=solved)
        if not still_open:
            break
    return Play(persona=persona.name, attempts=attempts, gave_up=False, words_solved=solved)


def play_all(
    puzzle: Puzzle, news: list[Article], llm: Groq, sample: int = 0, reads_news: bool = True
) -> list[Play]:
    """All three personas play the same puzzle, each on their own."""
    answers = {w.id: w.answer for w in puzzle.words}
    clues = [OpenClue(w.id, w.clue, tuple(w.cells())) for w in puzzle.words]
    return [
        play(clues, lambda word, guess: answers[word] == guess, p, news, llm, sample, reads_news)
        for p in PERSONAS
    ]


def _reading(persona: Persona, news: list[Article]) -> str:
    full = [f"## {a.title}\n{a.body}" for a in news if a.topic == persona.topic]
    headlines = [f"- {a.title}" for a in news if a.topic != persona.topic]
    return (
        "ARTICLES YOU READ IN FULL\n\n" + "\n\n".join(full)
        + "\n\nHEADLINES YOU ONLY GLANCED AT\n\n" + "\n".join(headlines)
    )


def _open_clues(clues, letters: dict, misfits: dict[str, str]) -> str:
    lines = []
    for c in clues:
        pattern = " ".join(letters.get(cell, "_") for cell in c.cells)
        note = f" - not {misfits[c.id]}, it does not fit" if c.id in misfits else ""
        lines.append(f"{c.id}: {c.clue} ({len(c.cells)} letters: {pattern}){note}")
    return "Open clues:\n" + "\n".join(lines)


def _fits(text: str, clue: OpenClue, letters: dict) -> bool:
    return (
        len(text) == len(clue.cells)
        and text.isascii()
        and text.isalpha()
        and all(letters.get(cell, ch) == ch for cell, ch in zip(clue.cells, text))
    )
