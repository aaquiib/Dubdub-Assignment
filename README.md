# Crossword engine that learns

Two agents. The **creator** turns one day's news into a 9x9 crossword with 8 connected words.
The **player** solves it as three personas. After each round the creator studies how they
played and changes itself, aiming for every persona to solve 5 or 6 of the 8 words.

- Final puzzles: [puzzles/](puzzles)
- Improvement log, written by the code: [runs/learn/improvement_log.md](runs/learn/improvement_log.md)
- Before and after learning, on the same unseen days: [runs/evaluation/evaluation.md](runs/evaluation/evaluation.md)
- One-page write-up: [WRITEUP.md](WRITEUP.md)

## Run it

You need [uv](https://docs.astral.sh/uv/), a [Groq](https://console.groq.com) key and a free
[Guardian](https://open-platform.theguardian.com/access/) developer key.

```
uv sync
cp .env.example .env        # then fill in both keys

uv run crossword learn                                        # all 5 learning rounds
uv run crossword final 2026-12-29 2026-12-30 2026-12-31       # the 3 final puzzles
uv run crossword evaluate 2026-12-29 2026-12-30 2026-12-31    # before vs after learning

uv run python PS/check_puzzle.py puzzles/final-1.json puzzles/final-2.json puzzles/final-3.json
uv run pytest
```

`learn` needs no input between rounds. `final` and `evaluate` refuse any day the creator has
learned from. You can pass other dates to every command.

**Rate limits.** The Groq client counts its own requests and tokens, waits for the per-minute
limits and stops before the daily ones. Every answer is saved in `data/cache`, so if a run
stops, repeat the same command later and it continues where it left off. To start from
scratch, delete `data/cache/llm` (keep `usage.json`, which holds the counts).

## How it works

```
news.py ──> creator.py ──> player.py ──> learner.py
 12 articles   8 words,       3 personas     what to change ──┐
               grid, clues                                    │
                  ▲                                           │
                  └──────────── creator_state.json ───────────┘
```

| File | Job |
|---|---|
| [news.py](src/crossword_engine/news.py) | Fetches one day of Guardian articles, 4 per topic |
| [creator.py](src/crossword_engine/creator.py) | Finds answers, picks the mix, writes and checks clues |
| [grid.py](src/crossword_engine/grid.py) | Places 8 crossing words with a backtracking search |
| [player.py](src/crossword_engine/player.py) | Plays as each persona, without ever receiving the answers |
| [learner.py](src/crossword_engine/learner.py) | Learns solve chances and clue rules from the play |
| [engine.py](src/crossword_engine/engine.py) | The learning loop, final run, comparison and logs |
| [llm.py](src/crossword_engine/llm.py) | Groq client with saved answers and rate limits |
