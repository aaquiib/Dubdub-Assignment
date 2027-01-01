"""Fits news words into a 9x9 crossword grid.

Plain search, no LLM: a layout is grown one crossing word at a time, backing up when
stuck. This is repeated from many random starts and the best layout is kept.
"""

import random
import re
from collections import Counter
from dataclasses import dataclass

SIZE = 9
WORDS = 8
MIN_LENGTH = 3
EMPTY = "#"
CROSSING_BONUS = 0.5  # how much one extra crossing is worth next to a word's own score

BRANCHES = 4  # options tried at each step before backing up
MAX_PER_SOURCE = 2  # so that one story does not fill the puzzle
MAX_STEPS = 60  # placements tried before giving up on a start

Cells = dict[tuple[int, int], str]

STEP = {"across": (0, 1), "down": (1, 0)}


@dataclass(frozen=True)
class Candidate:
    answer: str
    score: float = 1.0  # how much the creator wants this word
    group: str = ""  # which quota this word counts towards
    source: str = ""  # the article it came from; "" means no limit


@dataclass(frozen=True)
class Placement:
    candidate: Candidate
    row: int  # 0-based
    col: int
    direction: str

    def cells(self) -> list[tuple[int, int]]:
        dr, dc = STEP[self.direction]
        return [(self.row + i * dr, self.col + i * dc) for i in range(len(self.candidate.answer))]


@dataclass(frozen=True)
class PlacedWord:
    id: str
    direction: str
    row: int  # 1-based, as in the puzzle file
    col: int
    answer: str


@dataclass(frozen=True)
class Layout:
    grid: list[str]
    words: list[PlacedWord]
    crossings: int
    score: float


def is_valid_answer(answer: str) -> bool:
    return re.fullmatch(rf"[A-Z]{{{MIN_LENGTH},{SIZE}}}", answer) is not None


def build_layout(
    candidates: list[Candidate],
    quotas: dict[str, int] | None = None,
    seed: int = 0,
    tries: int = 100,
) -> Layout | None:
    """Pick 8 candidates and place them, or return None if no layout was found.

    `quotas` fixes how many words come from each group and must add up to 8.
    """
    if quotas is not None and sum(quotas.values()) != WORDS:
        raise ValueError(f"quotas must add up to {WORDS}, got {quotas}")
    for c in candidates:
        if not is_valid_answer(c.answer):
            raise ValueError(f"not a usable answer: {c.answer!r}")
    if len({c.answer for c in candidates}) != len(candidates):
        raise ValueError("duplicate answers in candidates")

    rng = random.Random(seed)
    best: Layout | None = None
    for _ in range(tries):
        placements = _grow(candidates, quotas, rng)
        if placements is None:
            continue
        layout = _to_layout(placements)
        if best is None or layout.score > best.score:
            best = layout
    return best


def _grow(
    candidates: list[Candidate], quotas: dict[str, int] | None, rng: random.Random
) -> list[Placement] | None:
    """Grow one layout from a random start, backing up when it gets stuck."""
    if quotas is not None:
        candidates = [c for c in candidates if quotas.get(c.group, 0) > 0]
    if not candidates:
        return None
    steps_left = MAX_STEPS

    def extend(placed: list[Placement], cells: Cells, options: list[Placement]):
        nonlocal steps_left
        if len(placed) == WORDS:
            return placed
        # The random term keeps the restarts different from each other.
        ranked = sorted(
            options,
            key=lambda p: p.candidate.score
            + CROSSING_BONUS * sum(cell in cells for cell in p.cells())
            + rng.random(),
            reverse=True,
        )
        for pick in ranked[:BRANCHES]:
            if steps_left == 0:
                return None
            steps_left -= 1
            result = extend(*add(pick, placed, cells, options))
            if result is not None:
                return result
        return None

    def add(pick: Placement, placed: list[Placement], cells: Cells, options: list[Placement]):
        placed = [*placed, pick]
        new = {cell: ch for cell, ch in zip(pick.cells(), pick.candidate.answer) if cell not in cells}
        cells = {**cells, **new}
        chosen = {p.candidate.answer for p in placed}
        used = Counter(p.candidate.group for p in placed)
        full = {
            s for s, n in Counter(p.candidate.source for p in placed).items() if s and n >= MAX_PER_SOURCE
        }
        words = [
            c
            for c in candidates
            if c.answer not in chosen
            and c.source not in full
            and (quotas is None or used[c.group] < quotas[c.group])
        ]
        # Old options stay legal unless the new word blocks them; new ones must cross it.
        allowed = {c.answer for c in words}
        kept = [o for o in options if o.candidate.answer in allowed and _fits(o, cells)]
        added = [o for c in words for o in _placements_through(c, new, cells)]
        return placed, cells, list(dict.fromkeys(kept + added))

    return extend(*add(_random_start(rng.choice(candidates), rng), [], {}, []))


def _random_start(c: Candidate, rng: random.Random) -> Placement:
    along, across = rng.randint(0, SIZE - len(c.answer)), rng.randrange(SIZE)
    if rng.random() < 0.5:
        return Placement(c, across, along, "across")
    return Placement(c, along, across, "down")


def _placements_through(c: Candidate, letters: Cells, cells: Cells) -> list[Placement]:
    """Every legal way to put this word through at least one of `letters`."""
    found = []
    for (row, col), letter in letters.items():
        for i, ch in enumerate(c.answer):
            if ch != letter:
                continue
            for direction, (dr, dc) in STEP.items():
                p = Placement(c, row - i * dr, col - i * dc, direction)
                if _fits(p, cells):
                    found.append(p)
    return found


def _fits(p: Placement, cells: Cells) -> bool:
    dr, dc = STEP[p.direction]
    path = p.cells()
    if not all(0 <= r < SIZE and 0 <= c < SIZE for r, c in (path[0], path[-1])):
        return False
    # The word must not run straight into another one.
    before, after = (p.row - dr, p.col - dc), (path[-1][0] + dr, path[-1][1] + dc)
    if before in cells or after in cells:
        return False
    new_cells = 0
    for (r, c), ch in zip(path, p.candidate.answer):
        if (r, c) in cells:
            if cells[r, c] != ch:
                return False
            continue
        new_cells += 1
        # A new letter must not touch a neighbour sideways: that would spell an extra word.
        if (r + dc, c + dr) in cells or (r - dc, c - dr) in cells:
            return False
    return new_cells > 0


def _to_layout(placements: list[Placement]) -> Layout:
    cells: Cells = {}
    for p in placements:
        cells.update(zip(p.cells(), p.candidate.answer))
    grid = ["".join(cells.get((r, c), EMPTY) for c in range(SIZE)) for r in range(SIZE)]

    # Standard numbering: left to right, top to bottom; words sharing a start share a number.
    starts = sorted({(p.row, p.col) for p in placements})
    number = {start: n for n, start in enumerate(starts, 1)}
    ordered = sorted(placements, key=lambda p: (number[p.row, p.col], p.direction))
    words = [
        PlacedWord(
            id=f"{number[p.row, p.col]}{p.direction[0].upper()}",
            direction=p.direction,
            row=p.row + 1,
            col=p.col + 1,
            answer=p.candidate.answer,
        )
        for p in ordered
    ]
    crossings = sum(len(p.candidate.answer) for p in placements) - len(cells)
    score = sum(p.candidate.score for p in placements) + CROSSING_BONUS * crossings
    return Layout(grid, words, crossings, score)
