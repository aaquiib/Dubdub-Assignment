"""Runs the whole assignment.

    crossword learn                       5 rounds of create -> play -> learn
    crossword final 2026-12-29 ...        3 puzzles from unseen days with the learned creator
    crossword evaluate 2026-12-29 ...     learned creator against the same creator without learning
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from .creator import CreatorError, Draft, create_puzzle
from .learner import (
    DIRECTNESS, KINDS, TARGET, CreatorState, Observation, Plan, fit, make_plans, reflect,
)
from .llm import Groq, LLMError
from .models import TOPICS, Play, Puzzle, official_errors
from .news import NewsError, get_news
from .player import PERSONAS, play_all

LEARNING_DAYS = [date(2026, 12, d) for d in (22, 23, 26, 27, 28)]
LEARN_DIR, PUZZLE_DIR, EVAL_DIR = Path("runs/learn"), Path("puzzles"), Path("runs/evaluation")
STATE_FILE = LEARN_DIR / "creator_state.json"


# The learning loop


def learn(days: list[date], llm: Groq) -> CreatorState:
    """One command, no manual steps: each round's play changes the creator for the next round."""
    state = CreatorState()
    log = []
    for number, day in enumerate(days, 1):
        print(f"\nRound {number}: news of {day}")
        news = get_news(day)
        draft = create_puzzle(f"round-{number}", news, state, llm)
        draft.puzzle.plays = play_all(draft.puzzle, news, llm)
        _save_puzzle(draft.puzzle, LEARN_DIR / f"round-{number}.json")

        improved = improve(state, number, draft, llm)
        log.append(_log_entry(number, draft, state, *improved))
        state = improved[0]
        _write(STATE_FILE, state.model_dump_json(indent=2))
        _write(LEARN_DIR / "improvement_log.json", json.dumps(log, indent=2, ensure_ascii=False))
        _write(LEARN_DIR / "improvement_log.md", _log_markdown(log))
        _print_play(draft.puzzle)
    return state


def improve(state: CreatorState, number: int, draft: Draft, llm: Groq) -> tuple[CreatorState, str]:
    """Turn one round of play into the next version of the creator."""
    seen = []
    results = []
    for word in draft.puzzle.words:
        kind = draft.kinds[word.id]
        outcomes = {}
        for play in draft.puzzle.plays:
            guess = next((a.guess for a in play.attempts if a.word == word.id), None)
            solved = guess == word.answer
            # Words left when a persona gave up count as unsolved: it was least sure of those.
            seen.append(
                Observation(
                    round=number, persona=play.persona, topic=word.topic, kind=kind,
                    directness=draft.plan.directness[kind], solved=solved,
                )
            )
            outcomes[play.persona] = (
                "solved" if solved else "not tried" if guess is None else f"wrong: {guess}" if guess else "blank"
            )
        results.append(
            {"answer": word.answer, "clue": word.clue, "kind": kind, "topic": word.topic, "outcomes": outcomes}
        )
    lesson = reflect(state, results, llm)
    improved = CreatorState(
        version=state.version + 1, observations=state.observations + seen, rules=lesson.rules
    )
    return improved, lesson.diagnosis


# The final puzzles and the comparison


def final(days: list[date], llm: Groq) -> None:
    state = _learned_state()
    _check_unseen(days)
    for number, day in enumerate(days, 1):
        news = get_news(day)
        puzzle = create_puzzle(f"final-{number}", news, state, llm).puzzle
        puzzle.plays = play_all(puzzle, news, llm)
        _save_puzzle(puzzle, PUZZLE_DIR / f"final-{number}.json")
        print(f"\nfinal-{number}: news of {day}")
        _print_play(puzzle)


def evaluate(days: list[date], llm: Groq, repeats: int) -> None:
    """Same days, same player, same code: only what was learned differs."""
    _check_unseen(days)
    creators = {"before learning": CreatorState(), "after learning": _learned_state()}
    report: dict = {"target": TARGET, "days": [str(d) for d in days], "results": []}
    for sample in range(repeats):  # first plays of everything come first, in case a limit is hit
        for number, day in enumerate(days, 1):
            news = get_news(day)
            for name, state in creators.items():
                puzzle = create_puzzle(f"final-{number}", news, state, llm).puzzle
                plays = play_all(puzzle, news, llm, sample)
                _add_result(report, name, day, sample, plays)
                if name == "before learning" and sample == 0:
                    puzzle.plays = plays
                    _save_puzzle(puzzle, EVAL_DIR / f"before-learning-{number}.json")
    for number, day in enumerate(days, 1):
        news = get_news(day)
        puzzle = create_puzzle(f"final-{number}", news, creators["after learning"], llm).puzzle
        _add_result(report, "after learning, player read no news", day, 0, play_all(puzzle, news, llm, 0, False))
    print(_evaluation_markdown(report))


def _add_result(report: dict, creator: str, day: date, sample: int, plays: list[Play]) -> None:
    report["results"].append(
        {"creator": creator, "day": str(day), "sample": sample, "solved": {p.persona: p.words_solved for p in plays}}
    )
    _write(EVAL_DIR / "evaluation.json", json.dumps(report, indent=2))
    _write(EVAL_DIR / "evaluation.md", _evaluation_markdown(report))


def _learned_state() -> CreatorState:
    if not STATE_FILE.exists():
        raise CreatorError("run `crossword learn` first")
    return CreatorState.model_validate_json(STATE_FILE.read_text(encoding="utf-8"))


def _check_unseen(days: list[date]) -> None:
    log = json.loads((LEARN_DIR / "improvement_log.json").read_text(encoding="utf-8"))
    if seen := {e["news_date"] for e in log} & {str(d) for d in days}:
        raise CreatorError(f"the creator has already learned from {sorted(seen)}")


# Reports


def on_target(solved: int) -> bool:
    return TARGET[0] <= solved <= TARGET[1]


def _preferred(state: CreatorState) -> Plan:
    """The mix the creator would choose if every kind of word were plentiful."""
    return make_plans(fit(state.observations), {f"{t}/{k}": 8 for t in TOPICS for k in KINDS})[0]


def _describe(state: CreatorState) -> dict:
    beliefs, plan = fit(state.observations), _preferred(state)
    return {
        "chance_of_solving": {
            how: {str(d): round(beliefs.chance(how, d), 2) for d in DIRECTNESS} for how in beliefs.base
        },
        "preferred_mix": {
            "headline_words": plan.count("headline"),
            "body_words": plan.count("body"),
            "headline_clue_directness": plan.directness["headline"],
            "body_clue_directness": plan.directness["body"],
        },
        "rules": state.rules,
    }


def _log_entry(number: int, draft: Draft, old: CreatorState, new: CreatorState, diagnosis: str) -> dict:
    before, after = _describe(old), _describe(new)
    changes = [
        f"{key.replace('_', ' ')}: {before['preferred_mix'][key]} -> {value}"
        for key, value in after["preferred_mix"].items()
        if value != before["preferred_mix"][key]
        # How direct the clues are means nothing for a kind of word that is not used.
        and not (key == "body_clue_directness" and after["preferred_mix"]["body_words"] == 0)
        and not (key == "headline_clue_directness" and after["preferred_mix"]["headline_words"] == 0)
    ]
    changes += [f"new rule: {r}" for r in new.rules if r not in old.rules]
    changes += [f"dropped rule: {r}" for r in old.rules if r not in new.rules]
    solved = {p.persona: p.words_solved for p in draft.puzzle.plays}
    return {
        "round": number,
        "news_date": str(draft.puzzle.news_date),
        "words_solved": solved,
        "gave_up": [p.persona for p in draft.puzzle.plays if p.gave_up],
        "personas_on_target": sum(map(on_target, solved.values())),
        "puzzle_plan": {"slots": draft.plan.slots, "directness": draft.plan.directness,
                        "expected_solves": {k: round(v, 1) for k, v in draft.plan.expected.items()}},
        "unresolved_clue_notes": draft.notes,
        "diagnosis": diagnosis,
        "changes": changes or ["no change needed"],
        "creator_before": before,
        "creator_after": after,
    }


def _log_markdown(log: list[dict]) -> str:
    names = [p.name for p in PERSONAS]
    lines = [
        "# Improvement log", "", "Written by `crossword learn`. Target: every persona solves 5 or 6 of 8.", "",
        "| Round | News | " + " | ".join(names) + " | On target |", "|---" * (len(names) + 3) + "|",
    ]
    for e in log:
        solved = " | ".join(str(e["words_solved"][n]) for n in names)
        lines.append(f"| {e['round']} | {e['news_date']} | {solved} | {e['personas_on_target']}/3 |")
    for e in log:
        plan = e["puzzle_plan"]
        mix = ", ".join(f"{n} {s}" for s, n in plan["slots"].items() if n)
        lines += [
            "", f"## Round {e['round']} ({e['news_date']})", "",
            f"- **Puzzle:** {mix}. Clue directness (1 oblique, 3 direct): "
            f"headline {plan['directness']['headline']}, body {plan['directness']['body']}.",
            "- **Solved:** " + ", ".join(
                f"{n} {e['words_solved'][n]} (creator expected {plan['expected_solves'][n]})"
                + (" and gave up" if n in e["gave_up"] else "") for n in names),
            f"- **What went wrong:** {e['diagnosis']}",
            "- **What the creator changed:**", *[f"  - {c}" for c in e["changes"]],
            "- **Chance of solving, as now believed** (at directness 1 / 2 / 3):",
            *[f"  - {how.replace('_', ' topic, ')}: " + " / ".join(f"{v:.0%}" for v in by.values())
              for how, by in e["creator_after"]["chance_of_solving"].items()],
        ]
    return "\n".join(lines) + "\n"


def _evaluation_markdown(report: dict) -> str:
    names = [p.name for p in PERSONAS]
    lines = [
        "# Is the improvement real?", "",
        "Same unseen days, same player, same code. Only what the creator learned differs.",
        "Play 1 of each puzzle is the official one; later plays only measure luck.", "",
        "| Creator | News | Play | " + " | ".join(names) + " | On target |", "|---" * (len(names) + 4) + "|",
    ]
    totals: dict[str, list[int]] = {}
    for r in sorted(report["results"], key=lambda r: (r["creator"] != "before learning", r["creator"], r["day"], r["sample"])):
        solved = [r["solved"][n] for n in names]
        totals.setdefault(r["creator"], []).extend(solved)
        lines.append(
            f"| {r['creator']} | {r['day']} | {r['sample'] + 1} | " + " | ".join(map(str, solved))
            + f" | {sum(map(on_target, solved))}/3 |"
        )
    lines += ["", "| Creator | Plays on target | Average solved | Average distance from 5-6 |", "|---|---|---|---|"]
    for name, solved in totals.items():
        distance = sum(max(TARGET[0] - s, s - TARGET[1], 0) for s in solved) / len(solved)
        lines.append(
            f"| {name} | {sum(map(on_target, solved))}/{len(solved)} | {sum(solved) / len(solved):.1f} | {distance:.2f} |"
        )
    return "\n".join(lines) + "\n"


def _print_play(puzzle: Puzzle) -> None:
    print("\n".join("  " + " ".join(row) for row in puzzle.grid))
    for w in puzzle.words:
        print(f"  {w.id:4}{w.answer:10}{w.clue}")
    for p in puzzle.plays:
        print(f"  {p.persona}: {p.words_solved}/8{' (gave up)' if p.gave_up else ''}")


def _save_puzzle(puzzle: Puzzle, path: Path) -> None:
    if errors := official_errors(puzzle):
        raise CreatorError(f"{path} fails check_puzzle.py: {errors}")
    _write(path, json.dumps(puzzle.model_dump(mode="json"), indent=2, ensure_ascii=False))


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    parser = argparse.ArgumentParser(prog="crossword", description="A news crossword engine that learns")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("learn", help="run the 5 learning rounds")
    p.add_argument("days", nargs="*", type=date.fromisoformat, default=LEARNING_DAYS)
    p = commands.add_parser("final", help="make the 3 final puzzles")
    p.add_argument("days", nargs=3, type=date.fromisoformat)
    p = commands.add_parser("evaluate", help="compare the creator before and after learning")
    p.add_argument("days", nargs="+", type=date.fromisoformat)
    p.add_argument("--repeats", type=int, default=1, help="times each puzzle is played")
    args = parser.parse_args()
    try:
        llm = Groq()
        if args.command == "learn":
            learn(args.days, llm)
        elif args.command == "final":
            final(args.days, llm)
        else:
            evaluate(args.days, llm, args.repeats)
    except (CreatorError, LLMError, NewsError) as e:
        sys.exit(f"\nstopped: {e}")
