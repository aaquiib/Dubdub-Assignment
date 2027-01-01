"""The player: three fixed personas that solve a puzzle from what they have read.

The player never receives the answers. It gets clues, word lengths and crossing letters,
and a `check` function that only says whether a guess was right, like a crossword app.
It keeps nothing between puzzles.
"""

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from .llm import Groq
from .models import Attempt, Play, Puzzle
from .news import Article

MODEL = "openai/gpt-oss-20b"
LOOKS = 3  # how many times a persona goes over the open clues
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


class Guess(BaseModel):
    model_config = ConfigDict(extra="forbid")
    word: str
    guess: str
    confidence: int


class Guesses(BaseModel):
    model_config = ConfigDict(extra="forbid")
    guesses: list[Guess]


SYSTEM = """You are {description}, doing a small crossword about one day's news.
You are an ordinary reader, not an expert. This is everything you read that day.

{reading}

Solve from what you read above, everyday knowledge and the crossing letters.
Give one guess for every open clue: a single word in capital letters that has exactly the
right length and matches the letters already shown. If nothing comes to mind, leave the
guess empty with confidence 0; do not force a word.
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
    letters: dict[tuple[int, int], str] = {}
    still_open = {c.id: c for c in clues}
    attempts: list[Attempt] = []
    solved = misses = 0

    for look in range(1, LOOKS + 1):
        last_look = look == LOOKS
        answer = llm.ask(
            MODEL, system, _open_clues(still_open.values(), letters), Guesses,
            max_tokens=2000, sample=sample,
        )
        best = {g.word: g for g in sorted(answer.guesses, key=lambda g: g.confidence)}
        ordered = sorted(
            still_open.values(),
            key=lambda c: best[c.id].confidence if c.id in best else -1,
            reverse=True,
        )
        for clue in ordered:
            guess = best.get(clue.id)
            text = guess.guess.strip().upper() if guess else ""
            # A word that does not fit the squares is never written in.
            if not _fits(text, clue, letters):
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


def _open_clues(clues, letters: dict) -> str:
    lines = []
    for c in clues:
        pattern = " ".join(letters.get(cell, "_") for cell in c.cells)
        lines.append(f"{c.id}: {c.clue} ({len(c.cells)} letters: {pattern})")
    return "Open clues:\n" + "\n".join(lines)


def _fits(text: str, clue: OpenClue, letters: dict) -> bool:
    return (
        len(text) == len(clue.cells)
        and text.isascii()
        and text.isalpha()
        and all(letters.get(cell, ch) == ch for cell, ch in zip(clue.cells, text))
    )
