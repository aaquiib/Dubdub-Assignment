# Crossword engine that learns

Two agents: a creator that turns one day's news into a 9x9 crossword, and a player
that solves it as three personas. The creator improves itself from how the player plays.

## Setup

```
uv sync
cp .env.example .env   # then add your API keys
```

## Tests

```
uv run pytest
```

## News

Articles come from the Guardian (free developer key) and are saved in `data/cache/news`.

```
uv run python -m crossword_engine.news 2026-12-30
```
