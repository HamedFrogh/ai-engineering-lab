from quad import audit, rules
from quad.report import failures, markdown

ZERO_KEYS = (
    "shown_violations",
    "forbidden_likes_accepted",
    "forbidden_messages_accepted",
    "matches_without_two_likes",
    "mutual_likes_without_match",
    "rows_left_after_deletion",
    "id_photos_kept_after_review",
)


def test_small_audit_finds_no_rule_breaks():
    result = audit.run(n_users=300, rounds=250, seed=5)
    for key in ZERO_KEYS:
        assert result[key] == 0, key
    assert result["race_pairs_with_exactly_one_match"] == result["race_pairs"]
    assert "Quad safety audit" in markdown(result)


def test_the_audit_catches_a_planted_bug(monkeypatch):
    """If dating forgot to check age, confirmation and preferences, the oracle must notice."""
    real = rules.can_pair

    def broken(a, b, mode, now, minors_friends_with_adults=False):
        if mode == "dating":
            return (
                a.id != b.id
                and rules.in_good_standing(a, now)
                and rules.in_good_standing(b, now)
                and a.dating_on
                and b.dating_on
            )
        return real(a, b, mode, now, minors_friends_with_adults)

    monkeypatch.setattr(rules, "can_pair", broken)
    result = audit.run(n_users=300, rounds=250, seed=5)
    assert result["shown_violations"] > 0
    assert result["forbidden_likes_accepted"] > 0
    kinds = result["violation_kinds"]
    assert kinds.get("dating preferences not mutual", 0) > 0
    assert any(f.startswith("profiles shown that break a rule") for f in failures(result))
