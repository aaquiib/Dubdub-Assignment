from datetime import UTC, date, datetime

import httpx
import pytest

from crossword_engine.news import MAX_WORDS, SECTIONS, NewsError, get_news

DAY = date(2026, 12, 30)


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("GUARDIAN_API_KEY", "secret-key")


NAMES = ["Apple", "Bravo", "Cedar", "Delta", "Eagle"]


def item(section, n, day="2026-12-30", words=400, title=None):
    title = title or f"{NAMES[n % 5]} wins"
    return {
        "id": f"{section}/{n}",
        "sectionId": section,
        "webTitle": title,
        "webUrl": f"https://www.theguardian.com/{section}/{n}",
        "webPublicationDate": f"{day}T09:00:00Z",
        "fields": {"headline": title, "bodyText": "Ten words make up this one very short plain sentence. " * (words // 10)},
    }


def fake_guardian(make_items, calls=None):
    def handler(request):
        if calls is not None:
            calls.append(request)
        sections = request.url.params["section"].split("|")
        return httpx.Response(200, json={"response": {"results": make_items(sections)}})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_takes_four_articles_per_topic_across_sections(tmp_path):
    client = fake_guardian(lambda sections: [item(s, n) for s in sections for n in range(5)])
    news = get_news(DAY, client, tmp_path)
    for topic, sections in SECTIONS.items():
        ids = [a.id for a in news if a.topic == topic]
        assert len(ids) == 4
        assert {i.split("/")[0] for i in ids} == set(sections)
    assert all(len(a.body.split()) <= MAX_WORDS and a.body.endswith(".") for a in news)


def test_second_call_uses_the_saved_copy(tmp_path):
    calls = []
    client = fake_guardian(lambda sections: [item(sections[0], n) for n in range(4)], calls)
    first = get_news(DAY, client, tmp_path)
    assert get_news(DAY, client, tmp_path) == first
    assert len(calls) == len(SECTIONS)


def test_wrong_day_and_short_articles_are_dropped(tmp_path):
    def items(sections):
        s = sections[0]
        good = [item(s, n) for n in range(4)]
        return [item(s, 98, day="2026-12-29"), item(s, 99, words=50), *good]

    news = get_news(DAY, fake_guardian(items), tmp_path)
    assert len(news) == 12
    assert not any(a.id.endswith(("/98", "/99")) for a in news)


def test_too_few_articles_is_an_error_and_is_not_saved(tmp_path):
    with pytest.raises(NewsError, match="only 1 usable"):
        get_news(DAY, fake_guardian(lambda sections: [item(sections[0], 1)]), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_errors_do_not_leak_the_key(tmp_path):
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    with pytest.raises(NewsError) as e:
        get_news(DAY, client, tmp_path)
    assert "401" in str(e.value) and "secret-key" not in str(e.value)


def test_unfinished_day_is_refused(tmp_path):
    with pytest.raises(NewsError, match="not over"):
        get_news(datetime.now(UTC).date(), cache=tmp_path)


def test_repeats_call_outs_and_deaths_are_skipped(tmp_path):
    def items(sections):
        s = sections[0]
        return [
            item(s, 90, title="Can Gucci boss stay on after comments about customers?"),
            item(s, 91, title="Gucci battles PR disaster after boss insults customers"),
            item(s, 92, title="Do you work for Poundstretcher? Tell us how you are affected"),
            item(s, 93, title="Goalkeeper and cup hero dies aged 54"),
            *[item(s, n) for n in range(3)],
        ]

    ids = {a.id.split("/")[1] for a in get_news(DAY, fake_guardian(items), tmp_path)}
    assert ids == {"90", "0", "1", "2"}
