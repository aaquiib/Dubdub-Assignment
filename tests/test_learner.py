from crossword_engine.learner import KINDS, Beliefs, Observation, fit, make_plans
from crossword_engine.models import TOPICS
from crossword_engine.player import PERSONAS

PLENTY = {f"{t}/{k}": 8 for t in TOPICS for k in KINDS}


def played(kind, solved, n=8, directness=2):
    return [
        Observation(round=1, persona=p.name, topic=t, kind=kind, directness=directness, solved=solved)
        for p in PERSONAS for t in TOPICS for _ in range(n)
    ]


def test_no_evidence_means_no_opinion():
    assert fit([]).chance("other_body", 2) == 0.5


def test_beliefs_follow_the_evidence():
    beliefs = fit(played("headline", True) + played("body", False))
    assert beliefs.chance("other_headline", 2) > 0.85
    assert beliefs.chance("other_body", 2) < 0.15


def test_evidence_that_direct_clues_help_is_learned():
    beliefs = fit(played("body", True, directness=3) + played("body", False, directness=1))
    assert beliefs.slope > Beliefs().slope


def test_plans_get_harder_after_easy_puzzles_and_easier_after_hard_ones():
    def expected(observations):
        plan = make_plans(Beliefs(base=dict(fit(observations).base)), PLENTY)[0]
        fresh = Beliefs({"own_headline": 2, "other_headline": 2, "own_body": 1, "other_body": -1.5})
        return sum(
            n * fresh.chance(f"{'own' if p.topic == s.split('/')[0] else 'other'}_{s.split('/')[1]}", plan.directness[s.split("/")[1]])
            for s, n in plan.slots.items() for p in PERSONAS
        )

    easy = played("headline", True) + played("body", True)
    hard = played("headline", False) + played("body", False)
    assert expected(easy) < expected(hard)


def test_plans_respect_the_days_words_and_keep_every_topic():
    inventory = {**PLENTY, "sports/headline": 1, "entertainment/body": 0}
    for plan in make_plans(Beliefs(), inventory):
        assert sum(plan.slots.values()) == 8
        assert plan.slots["sports/headline"] <= 1 and plan.slots["entertainment/body"] == 0
        for t in TOPICS:
            assert 2 <= sum(plan.slots[f"{t}/{k}"] for k in KINDS) <= 4


def test_realistic_beliefs_give_mostly_shared_words():
    beliefs = Beliefs({"own_headline": 3, "other_headline": 2.5, "own_body": 1.5, "other_body": -1.5})
    plan = make_plans(beliefs, PLENTY)[0]
    assert 4 <= plan.count("headline") <= 6
    assert all(5 <= e <= 6 for e in plan.expected.values())


def test_failing_direct_clues_does_not_make_oblique_clues_look_easier():
    beliefs = fit(played("headline", False, directness=3) + played("body", False, directness=3))
    assert beliefs.chance("other_body", 1) <= beliefs.chance("other_body", 3)
