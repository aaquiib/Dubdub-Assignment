"""The puzzle file format from the assignment."""

import importlib.util
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from .grid import STEP

TOPICS = ["sports", "entertainment", "current_affairs"]


class Source(BaseModel):
    title: str
    url: str
    published_date: date


class Word(BaseModel):
    id: str
    direction: str
    row: int
    col: int
    answer: str
    clue: str
    topic: str
    source: Source

    def cells(self) -> list[tuple[int, int]]:
        dr, dc = STEP[self.direction]
        return [(self.row + i * dr, self.col + i * dc) for i in range(len(self.answer))]


class Attempt(BaseModel):
    word: str
    guess: str


class Play(BaseModel):
    persona: str
    attempts: list[Attempt]
    gave_up: bool
    words_solved: int


class Puzzle(BaseModel):
    puzzle_id: str
    news_date: date
    grid: list[str]
    words: list[Word]
    plays: list[Play] = []


def official_errors(puzzle: Puzzle) -> list[str]:
    """Problems found by dubdub's check_puzzle.py."""
    path = Path(__file__).parents[2] / "PS" / "check_puzzle.py"
    spec = importlib.util.spec_from_file_location("check_puzzle", path)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    return checker.check(puzzle.model_dump(mode="json"))
