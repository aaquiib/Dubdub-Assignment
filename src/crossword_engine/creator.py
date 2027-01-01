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

MAX_CLUE_WORDS = 16
REWRITES = 2
GRID_ATTEMPTS = 4
MIN_FAMILIAR = 3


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
    familiar: int
    interest: int


class Ideas(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ideas: list[Idea]


FIND_WORDS = """You pick answers for a news crossword that ordinary people play for fun.
From each article, pick 5 answers: 2 that appear in its headline and 3 that appear only in its text.

Each answer must be one single word of 3 to 8 letters, copied exactly as the article spells it, and
central to the story: if it were removed, the story would change.
Best are everyday nouns the story is really about (TYCOON, BATTERY, HACKERS, CHOIR, MAGICIAN) and
names nearly everyone knows (CHELSEA, KYLIE, NETFLIX). In the text, look for nouns before names.

Never pick: first names, half of a longer name (SOUTH from South Africa), people or characters only
fans would know, filler words (PEOPLE, LIFE, SERIES, WELCOME), numbers, abbreviations, or anything
about death, abuse or violence.
familiar: 1 to 5, how well an ordinary newspaper reader knows this word or name before reading.
interest: 1 to 5, how vivid it is and how close to the heart of the story."""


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
            if idea.familiar < MIN_FAMILIAR or _is_half_a_name(answer, article) or _is_abbreviation(answer, article):
                continue
            evidence = _evidence(answer, article)
            if not evidence or any(_same_stem(answer, other) for other in found):
                continue
            kind = "headline" if any(_same_stem(answer, w) for w in headline_words) else "body"
            found[answer] = NewsWord(answer, article, kind, evidence, min(5, max(1, idea.interest)))
    return list(found.values())


def _is_half_a_name(answer: str, article: Article) -> bool:
    """True if the word is always followed by another name, like SOUTH in South Africa."""
    words = re.findall(r"[A-Za-z]+|[^\sA-Za-z]+", _plain(f"{article.title} . {article.body} ."))
    after = [b for a, b in zip(words, words[1:]) if a.upper() == answer and a[0].isupper()]
    return bool(after) and all(b[0].isupper() for b in after)


def _is_abbreviation(answer: str, article: Article) -> bool:
    """True for spellings such as MPs, BBC or iOS."""
    spellings = [w for w in re.findall(r"[A-Za-z]+", _plain(f"{article.title} {article.body}")) if w.upper() == answer]
    return bool(spellings) and all(any(c.isupper() for c in w[1:]) for w in spellings)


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
        layout = build_layout(candidates, plan.slots, seed=seed, tries=20)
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
Each clue defines its answer through today's news, in 5 to 12 words, built on ONE fact from the
evidence. Someone who remembers the headline or story should be able to say "oh, that one!"
It should read like a person wrote it: lively, short, no lists, no piled-up statistics.
It must match the answer's grammar (plural for plural, person for person) and be strictly true.
Never use the answer, a form of it, or any other answer in the list. Do not mention letter counts,
"the article" or "the headline".

Match the directness asked for:
1 = oblique: a wry hint or light wordplay that names nobody.
    MERGER: When two rival airlines decide one logo is enough
2 = fair: what the answer is or did in the story, with one telling detail.
    WICKET: It fell on the last ball to seal a one-run win
3 = direct: a plain definition plus who or where the story is about.
    BUDGET: Annual spending plan in which the city raised school funding
{rules}"""

REVIEW_CLUES = """You are the last check before a news crossword is printed. Report a clue only if:
- it states something the evidence contradicts, or
- a solver who knew the story would still not be led to the answer, or
- its grammar does not match the answer.
Leaving out detail, simplifying, wit and difficulty are all fine: do not report them.
Say what is wrong in under 20 words. Most clues are fine, so return an empty list if they are."""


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
    todo = list(by_answer)  # only clues that still have a problem are rewritten and rechecked

    for _ in range(REWRITES + 1):
        for c in llm.ask(MODEL, system, request, Clues, max_tokens=3000, effort="medium").clues:
            answer = c.answer.strip().upper()
            if answer in todo:
                clues[answer] = " ".join(c.clue.replace("\u2011", "-").split()).rstrip(".")
        broken = {a: p for a in todo if (p := _clue_problem(a, clues.get(a, ""), list(by_answer)))}
        checked = "\n".join(f"{facts[a]}\n  clue: {clues[a]}" for a in todo if a not in broken)
        review = llm.ask(MODEL, REVIEW_CLUES, checked, Review, max_tokens=2000).problems if checked else []
        found = {p.answer.strip().upper(): p.problem for p in review}
        problems = {a: p for a, p in found.items() if a in todo} | broken
        todo = [a for a in todo if a in problems]
        if not todo:
            break
        request = (
            "Rewrite only these clues, in 5 to 12 words, and fix the problem given. The other answers in the "
            f"grid, which no clue may use, are: {', '.join(a for a in by_answer if a not in todo) or 'none'}.\n\n"
            + "\n".join(f"{facts[a]}\n  old clue: {clues.get(a, '')}\n  problem: {problems[a]}" for a in todo)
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
        answers = [w.answer for w in picked]
        unusable = {a: p for a in answers if (p := _clue_problem(a, clues.get(a, ""), answers))}
        # Clues that break a hard rule are never used. A doubt from the reviewer alone is
        # worth one more grid, then it is accepted and noted in the log.
        if not problems or (not unusable and attempt > 1):
            break
        words = [w for w in words if w.answer not in problems]
    else:
        raise CreatorError(f"no grid had a usable clue for every word; last problems: {unusable}")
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
