"""What the creator learns from how the personas played.

Two things are learned:
1. How likely a persona is to solve each kind of word (a small logistic model, refitted on
   every word played so far). This decides the word mix and how direct the clues are.
2. Short clue-writing rules, rewritten by an LLM after looking at the wrong guesses.
"""

import math
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import product

from pydantic import BaseModel, ConfigDict

from .grid import WORDS
from .llm import Groq
from .models import TOPICS
from .player import PERSONAS, Persona

MODEL = "openai/gpt-oss-120b"
TARGET = (5, 6)
KINDS = ["headline", "body"]  # is the answer in a headline, or only inside an article?
DIRECTNESS = [1, 2, 3]
MAX_RULES = 6


class Observation(BaseModel):
    """One persona's result on one word."""

    round: int
    persona: str
    topic: str
    kind: str
    directness: int
    solved: bool


class CreatorState(BaseModel):
    """Everything the creator carries from one round to the next."""

    version: int = 0
    observations: list[Observation] = []
    rules: list[str] = []


def access(persona: Persona, topic: str, kind: str) -> str:
    """How the persona could have met the answer: own topic is read in full."""
    return f"{'own' if persona.topic == topic else 'other'}_{kind}"


@dataclass
class Beliefs:
    """Chance of solving = sigmoid(base for the kind of access + slope * directness)."""

    base: dict[str, float] = field(
        default_factory=lambda: {f"{who}_{kind}": 0.0 for who in ("own", "other") for kind in KINDS}
    )
    slope: float = 0.5

    def chance(self, how: str, directness: int) -> float:
        return _sigmoid(self.base[how] + self.slope * (directness - 2))


BASE_SPREAD = 1.5  # before any evidence: anything from about 20% to 80% is plausible
SLOPE_MEAN, SLOPE_SPREAD = 0.5, 0.5  # more direct clues are probably easier


def fit(observations: list[Observation]) -> Beliefs:
    """Most likely beliefs given all play so far, starting from an open-minded prior."""
    personas = {p.name: p for p in PERSONAS}
    cells: dict[tuple[str, int], list[int]] = defaultdict(lambda: [0, 0])
    for o in observations:
        cell = cells[access(personas[o.persona], o.topic, o.kind), o.directness]
        cell[0] += o.solved
        cell[1] += 1

    b = Beliefs()
    for _ in range(3000):
        base_step = {how: -v / BASE_SPREAD**2 for how, v in b.base.items()}
        slope_step = (SLOPE_MEAN - b.slope) / SLOPE_SPREAD**2
        for (how, d), (solved, seen) in cells.items():
            error = solved - seen * b.chance(how, d)
            base_step[how] += error
            slope_step += error * (d - 2)
        rate = 1 / (4 + len(observations) / 4)
        for how, step in base_step.items():
            b.base[how] += rate * step
        b.slope = max(0.0, b.slope + rate * slope_step)  # a plainer clue is never harder
    return b


@dataclass(frozen=True)
class Plan:
    slots: dict[str, int]  # "topic/kind" -> number of words
    directness: dict[str, int]  # kind -> 1 (oblique) to 3 (direct)
    expected: dict[str, float]  # persona -> expected words solved
    on_target: float  # average chance of a persona landing on 5 or 6

    def count(self, kind: str) -> int:
        return sum(n for slot, n in self.slots.items() if slot.endswith(kind))


def make_plans(beliefs: Beliefs, inventory: dict[str, int], limit: int = 60) -> list[Plan]:
    """Best word mixes for today's news, best first.

    `inventory` is how many answers are available per slot. Every topic gets 2 to 4 words
    so that no persona is left out.
    """
    options = {
        t: [
            (h, b)
            for h, b in product(range(5), repeat=2)
            if 2 <= h + b <= 4
            and h <= inventory.get(f"{t}/headline", 0)
            and b <= inventory.get(f"{t}/body", 0)
        ]
        for t in TOPICS
    }
    mixes = [m for m in product(*options.values()) if sum(map(sum, m)) == WORDS]
    ranked = []
    for h_direct, b_direct in product(DIRECTNESS, repeat=2):
        directness = {"headline": h_direct, "body": b_direct}
        chance = {
            (p.name, t, k): beliefs.chance(access(p, t, k), directness[k])
            for p in PERSONAS for t in TOPICS for k in KINDS
        }
        for mix in mixes:
            slots = {f"{t}/{k}": n for t, pair in zip(TOPICS, mix) for k, n in zip(KINDS, pair)}
            expected, hits = {}, []
            for p in PERSONAS:
                chances = [
                    chance[p.name, t, k] for t in TOPICS for k in KINDS for _ in range(slots[f"{t}/{k}"])
                ]
                expected[p.name] = sum(chances)
                hits.append(_chance_on_target(chances))
            plan = Plan(slots, directness, expected, sum(hits) / len(hits))
            # When no plan is likely to hit the target, get as close to it as possible.
            # After that, prefer the most even spread over topics and kinds.
            miss = sum(abs(e - sum(TARGET) / 2) for e in expected.values())
            unevenness = sum(sum(pair) ** 2 for pair in mix) + sum(n * n for n in slots.values())
            ranked.append((-round(plan.on_target, 3), round(miss, 2), unevenness, plan))
    ranked.sort(key=lambda r: r[:3])

    best: dict[tuple, Plan] = {}  # one plan per mix: retries are for finding another grid
    for *_, plan in ranked:
        best.setdefault(tuple(plan.slots.values()), plan)
        if len(best) == limit:
            break
    return list(best.values())


def _chance_on_target(chances: list[float]) -> float:
    solved = [1.0]  # solved[k] = chance of exactly k words so far
    for p in chances:
        solved = [
            (solved[k] * (1 - p) if k < len(solved) else 0) + (solved[k - 1] * p if k else 0)
            for k in range(len(solved) + 1)
        ]
    return sum(solved[k] for k in TARGET if k < len(solved))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


class Lesson(BaseModel):
    model_config = ConfigDict(extra="forbid")
    diagnosis: str
    rules: list[str]


REFLECT = """You improve a news crossword creator by studying how three readers played its puzzle.
You keep a short list of clue-writing rules. How hard the puzzle should be is set elsewhere, so
your rules must be about clue craft only: ambiguity, clues that point to a different word,
missing or misleading detail, wrong word form, clues that give nothing to hold on to.

Return:
- diagnosis: 1 or 2 plain sentences on what the wrong guesses show. Mention the actual words.
- rules: the full updated list, at most {max_rules}. Keep rules that still hold, reword or drop
  ones the evidence contradicts, add new ones only when wrong guesses support them. Each rule is
  one general instruction under 25 words that applies to any day's news, with no names from today.
The writer may never put the answer, part of it or its letters in a clue, so never ask for that.
Rules must not repeat or contradict each other; three good rules are better than six vague ones.
Blank guesses mean the reader had no idea. A word nobody tried was left when the reader gave up."""


def reflect(state: CreatorState, results: list[dict], llm: Groq) -> Lesson:
    lines = []
    for r in results:
        lines.append(f"{r['answer']} - clue: {r['clue']} [answer found in: {r['kind']}, topic: {r['topic']}]")
        lines += [f"    {persona}: {outcome}" for persona, outcome in r["outcomes"].items()]
    rules = "\n".join(f"- {r}" for r in state.rules) or "(none yet)"
    lesson = llm.ask(
        MODEL,
        REFLECT.format(max_rules=MAX_RULES),
        f"Current rules:\n{rules}\n\nHow the puzzle was played:\n" + "\n".join(lines),
        Lesson,
        max_tokens=2000,
    )
    return Lesson(diagnosis=lesson.diagnosis, rules=lesson.rules[:MAX_RULES])
