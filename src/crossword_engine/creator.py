"""The creator: turns one day's news into a crossword, guided by what it has learned.

The LLM proposes answers and writes clues. Code decides the word mix, builds the grid and
checks everything that can be checked exactly.
"""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from .grid import Candidate, Layout, build_layout, is_valid_answer
from .learner import MODEL, CreatorState, Plan, fit, make_plans
from .llm import Groq
from .models import TOPICS, Puzzle, Source, Word
from .news import Article

REVIEWER = "qwen/qwen3.8-27b"  # a different model, so it does not share the writer's blind spots
MAX_CLUE_WORDS = 16
REWRITES = 2
GRID_ATTEMPTS = 3


class CreatorError(Exception):
    pass


@dataclass(frozen=True)
class NewsWord:
    """An answer the day's news can support."""

    answer: str
    article: Article
    kind: str  # "headline" if any headline shows it, otherwise "body"
    evidence: str
    interest: int


@dataclass(frozen=True)
class Draft:
    puzzle: Puzzle
    plan: Plan
    kinds: dict[str, str]  # word id -> kind
    notes: list[str]  # anything the reviewer was still unhappy with


# Step 1: find answers in the news


class Idea(BaseModel):
    model_config = ConfigDict(extra="forbid")
    article: int
    answer: str
    interest: int


class Ideas(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ideas: list[Idea]


FIND_WORDS = """You pick answers for a news crossword that ordinary people play for fun.
From each article, pick 5 answers: 2 that appear in its headline and 3 that appear only in its text.

Each answer must be:
- one single word of 3 to 8 letters, copied exactly as the article spells it (a surname alone is fine)
- central to the story: if it were removed, the story would change
- known to most newspaper readers: famous people, places, teams, brands and titles, or a concrete
  everyday noun that the story is really about (such as TYCOON, BATTERY, HACKERS, CHOIR)

Avoid first names, half of a longer name (SOUTH from South Africa), little-known people and fictional
characters, vague or filler words (PEOPLE, LIFE, SERIES, WELCOME), numbers, abbreviations, and
anything about death, abuse or violence.
interest, be strict: 5 = famous or vivid and the heart of the story, 3 = fine, 1 = obscure or bland."""


def find_words(news: list[Article], llm: Groq) -> list[NewsWord]:
    headline_words = {w for a in news for w in _words(a.title)}
    found: dict[str, NewsWord] = {}
    for topic in TOPICS:
        articles = [a for a in news if a.topic == topic]
        text = "\n\n".join(f"ARTICLE {i}\nHeadline: {a.title}\n{a.body}" for i, a in enumerate(articles, 1))
        for idea in llm.ask(MODEL, FIND_WORDS, text, Ideas, max_tokens=2500).ideas:
            answer = _plain(idea.answer).strip().upper()
            if not is_valid_answer(answer) or not 1 <= idea.article <= len(articles):
                continue
            article = articles[idea.article - 1]
            evidence = _evidence(answer, article)
            if not evidence or any(_same_stem(answer, other) for other in found):
                continue
            kind = "headline" if any(_same_stem(answer, w) for w in headline_words) else "body"
            found[answer] = NewsWord(answer, article, kind, evidence, min(5, max(1, idea.interest)))
    return list(found.values())


def _evidence(answer: str, article: Article) -> str:
    """The sentences that contain the answer; empty if the article never uses the word."""
    sentences = re.split(r"(?<=[.!?])\s+", article.body)
    hits = [s for s in sentences if answer in _words(s)]
    if hits:
        return " ".join(hits[:2])
    return sentences[0] if answer in _words(article.title) else ""


# Step 2: choose the mix and build the grid


def lay_out(words: list[NewsWord], plans: list[Plan], seed: int = 0) -> tuple[Layout, Plan]:
    candidates = [
        Candidate(w.answer, w.interest / 5, f"{w.article.topic}/{w.kind}", w.article.id) for w in words
    ]
    for plan in plans:
        layout = build_layout(candidates, plan.slots, seed=seed, tries=40)
        if layout:
            return layout, plan
    raise CreatorError(f"no grid found for any of {len(plans)} plans with {len(words)} words")


# Step 3: write the clues


class Clue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str
    clue: str


class Clues(BaseModel):
    model_config = ConfigDict(extra="forbid")
    clues: list[Clue]


class Problem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str
    problem: str


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    problems: list[Problem]


WRITE_CLUES = """You write clues for a news crossword that ordinary people play for fun.
Each clue is a lively phrase under 15 words, about the news event in the evidence, and true to it.
It must fit the answer's grammar (plural for plural, person for person) and define the answer itself,
not just describe the story around it. Every fact in it must be in the evidence; never embellish.
Never use the answer, a form of it, or any other answer in the list. Do not mention letter counts,
"the article" or "the headline".

Match the directness asked for:
1 = oblique: hint through a consequence, nickname or light wordplay; do not name who or what the story is about.
2 = fair: describe the answer's part in the story with one identifying detail.
3 = direct: state the key facts plainly, naming the other people or places involved.
{rules}"""

REVIEW_CLUES = """You check news crossword clues before they are printed. List only real problems:
- the clue says something the evidence does not support
- the clue does not lead to its answer, or does not fit its grammar
- a different common word of the same length fits clearly better
- the clue is dull filler or hard to understand
Do not report a clue for being hard or easy. Say what is wrong in under 20 words.
Return an empty list if all clues are fine."""


def write_clues(
    words: list[NewsWord], plan: Plan, rules: list[str], llm: Groq
) -> tuple[dict[str, str], dict[str, str]]:
    """Returns a clue per answer, and the problems that rewriting did not solve."""
    system = WRITE_CLUES.format(
        rules="\nRules learned from earlier puzzles:\n" + "\n".join(f"- {r}" for r in rules) if rules else ""
    )
    by_answer = {w.answer: w for w in words}
    facts = {
        w.answer: f"{w.answer} (directness {plan.directness[w.kind]})\n"
        f"  headline: {w.article.title}\n  evidence: {w.evidence}"
        for w in words
    }
    request = "Write one clue for each answer.\n\n" + "\n".join(facts.values())
    clues: dict[str, str] = {}
    problems: dict[str, str] = {}

    for round_ in range(REWRITES + 1):
        for c in llm.ask(MODEL, system, request, Clues, max_tokens=3000, effort="medium").clues:
            answer = c.answer.strip().upper()
            if answer in by_answer and (round_ == 0 or answer in problems):
                clues[answer] = " ".join(c.clue.split()).rstrip(".")
        broken = {a: p for a in by_answer if (p := _clue_problem(a, clues.get(a, ""), list(by_answer)))}
        checked = "\n".join(
            f"{facts[a]}\n  clue: {clues[a]}" for a in by_answer if a not in broken
        )
        review = llm.ask(REVIEWER, REVIEW_CLUES, checked, Review, max_tokens=2000).problems if checked else []
        problems = {p.answer.strip().upper(): p.problem for p in review}
        problems = {a: p for a, p in problems.items() if a in by_answer} | broken
        if not problems:
            break
        request = (
            "Rewrite only these clues and fix the problem given. The other answers in the grid, which "
            f"no clue may use, are: {', '.join(a for a in by_answer if a not in problems) or 'none'}.\n\n"
            + "\n".join(f"{facts[a]}\n  old clue: {clues.get(a, '')}\n  problem: {p}" for a, p in problems.items())
        )
    return clues, problems


def _clue_problem(answer: str, clue: str, answers: list[str]) -> str:
    """Rules that code can check exactly. Empty string means the clue is fine."""
    if not clue:
        return "no clue was written"
    if len(clue.split()) > MAX_CLUE_WORDS:
        return f"longer than {MAX_CLUE_WORDS} words"
    if answer.lower() in re.sub(r"[^a-z]", "", _plain(clue).lower()):
        return "the clue contains the answer"  # also across word gaps, as the checker does
    for word in _words(clue):
        for other in answers:
            if _same_stem(word, other):
                return f"the clue gives away the answer {other}"
    return ""


# All steps together


def create_puzzle(puzzle_id: str, news: list[Article], state: CreatorState, llm: Groq) -> Draft:
    words = find_words(news, llm)
    inventory = Counter(f"{w.article.topic}/{w.kind}" for w in words)
    plans = make_plans(fit(state.observations), inventory)
    if not plans:
        raise CreatorError(f"not enough usable words in the news: {dict(inventory)}")

    chosen = {w.answer: w for w in words}
    for attempt in range(1, GRID_ATTEMPTS + 1):
        layout, plan = lay_out(words, plans)
        picked = [chosen[p.answer] for p in layout.words]
        clues, problems = write_clues(picked, plan, state.rules, llm)
        if not problems:
            break
        if attempt < GRID_ATTEMPTS:  # these words resist a good clue: build a grid without them
            words = [w for w in words if w.answer not in problems]
    if unusable := {a: p for a in clues if (p := _clue_problem(a, clues[a], list(clues)))}:
        raise CreatorError(f"clues still break the rules after rewriting: {unusable}")
    notes = [f"{a}: {p}" for a, p in problems.items()]
    puzzle = Puzzle(
        puzzle_id=puzzle_id,
        news_date=news[0].published_date,
        grid=layout.grid,
        words=[
            Word(
                **vars(p),
                clue=clues[p.answer],
                topic=w.article.topic,
                source=Source(title=w.article.title, url=w.article.url, published_date=w.article.published_date),
            )
            for p, w in zip(layout.words, picked)
        ],
    )
    return Draft(puzzle, plan, {p.id: w.kind for p, w in zip(layout.words, picked)}, notes)


def _plain(text: str) -> str:
    """Drop accents, so that Beyoncé becomes Beyonce."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _words(text: str) -> set[str]:
    return {w.upper() for w in re.findall(r"[A-Za-z]+", _plain(text))}


def _same_stem(a: str, b: str) -> bool:
    """STRIKE and STRIKES, or BUDGET and BUDGETS: one is the other plus a short ending."""
    short, long = sorted((a, b), key=len)
    return len(short) >= 3 and long.startswith(short) and (
        long == short or long[len(short):] in {"S", "ES", "ED", "D", "ER", "ERS", "R", "RS", "ING", "N", "NS"}
    )
