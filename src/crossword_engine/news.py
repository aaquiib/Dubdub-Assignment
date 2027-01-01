"""Gets one day's news from the Guardian and keeps a local copy.

Usage: python -m crossword_engine.news 2026-12-30 [more dates ...]
"""

import os
import re
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, TypeAdapter

API_URL = "https://content.guardianapis.com/search"
CACHE = Path("data/cache/news")
SECTIONS = {
    "sports": ["sport", "football"],
    "entertainment": ["film", "music", "tv-and-radio"],
    "current_affairs": ["politics", "business", "technology"],
}
PER_TOPIC = 4  # kept small so a persona's reading fits Groq's per-minute token limit
MIN_WORDS = 150  # shorter pieces are captions and notices
MAX_WORDS = 250  # the opening of a story is also where its main facts are
# Headlines that do not belong in a puzzle: questions to readers, and deaths.
SKIP = re.compile(
    r"^(do|did|are|have|were) you\b|\b(tell|share with) us\b"
    r"|\b(obituary|dies|died|dead|deaths?|killed|murder(ed)?|rape|abuse|sexual assault)\b",
    re.IGNORECASE,
)


class NewsError(Exception):
    pass


class Article(BaseModel):
    id: str
    title: str
    url: str
    published_date: date
    topic: str
    body: str


def get_news(day: date, client: httpx.Client | None = None, cache: Path = CACHE) -> list[Article]:
    """Return the day's articles, 4 per topic, fetching them only the first time."""
    if day >= datetime.now(UTC).date():
        raise NewsError(f"{day} is not over yet, so its news is incomplete")
    path = cache / f"{day}.json"
    articles = TypeAdapter(list[Article])
    if path.exists():
        return articles.validate_json(path.read_bytes())

    pause = 0 if client else 1.1  # the free key allows one request a second
    client = client or httpx.Client(timeout=30)
    news = []
    for topic in SECTIONS:
        news += _fetch_topic(topic, day, client)
        time.sleep(pause)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(articles.dump_json(news, indent=2))
    return news


def _fetch_topic(topic: str, day: date, client: httpx.Client) -> list[Article]:
    load_dotenv()
    key = os.environ.get("GUARDIAN_API_KEY")
    if not key:
        raise NewsError("GUARDIAN_API_KEY is missing: add it to .env")
    response = client.get(
        API_URL,
        params={
            "api-key": key,
            "section": "|".join(SECTIONS[topic]),
            "from-date": day.isoformat(),
            "to-date": day.isoformat(),
            "type": "article",
            "show-fields": "headline,bodyText",
            "page-size": 50,
        },
    )
    # Not raise_for_status(): its message includes the URL, and so the API key.
    if response.status_code != 200:
        raise NewsError(f"Guardian API returned {response.status_code} for {topic} on {day}")

    by_section: dict[str, list[Article]] = {s: [] for s in SECTIONS[topic]}
    for item in response.json()["response"]["results"]:
        fields = item.get("fields", {})
        body = " ".join(fields.get("bodyText", "").split())
        published = item["webPublicationDate"][:10]
        if published != day.isoformat() or len(body.split()) < MIN_WORDS:
            continue
        title = " ".join((fields.get("headline") or item["webTitle"]).split())
        if SKIP.search(title):
            continue
        by_section.setdefault(item["sectionId"], []).append(
            Article(
                id=item["id"],
                title=title,
                url=item["webUrl"],
                published_date=published,
                topic=topic,
                body=_trim(body),
            )
        )
    picked = _take_turns(list(by_section.values()), PER_TOPIC)
    if len(picked) < PER_TOPIC:
        raise NewsError(f"only {len(picked)} usable {topic} articles on {day}")
    return picked


def _take_turns(groups: list[list[Article]], limit: int) -> list[Article]:
    """Take one article from each section in turn, skipping repeats of a story already picked."""
    picked: list[Article] = []
    for i in range(max(map(len, groups))):
        for group in groups:
            if i < len(group) and not any(_same_story(group[i], a) for a in picked):
                picked.append(group[i])
    return picked[:limit]


def _same_story(a: Article, b: Article) -> bool:
    def key_words(title: str) -> set[str]:
        return set(re.findall(r"[a-z]{4,}", title.lower()))

    return len(key_words(a.title) & key_words(b.title)) >= 3


def _trim(text: str) -> str:
    """Cut to MAX_WORDS, ending on a full sentence where possible."""
    words = text.split()
    if len(words) <= MAX_WORDS:
        return text
    cut = " ".join(words[:MAX_WORDS])
    ends = [m.end() for m in re.finditer(r"[.!?][\"'”’]?(?=\s)", cut)]
    return cut[: ends[-1]] if ends else cut


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        for arg in sys.argv[1:]:
            print(arg)
            for a in get_news(date.fromisoformat(arg)):
                print(f"  {a.topic:16} {len(a.body.split()):4} words  {a.title}")
    except NewsError as e:
        sys.exit(f"error: {e}")
