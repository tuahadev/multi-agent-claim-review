"""Policy retrieval: plain-language questions must find the right rule."""
import pytest

from src.tools.policy_rag import load_rules, search_policy


def test_rules_parsed_with_ids():
    ids = [r["rule_id"] for r in load_rules()]
    assert len(ids) == len(set(ids)) >= 15
    assert {"COV-1", "LIM-2", "DOC-2"} <= set(ids)


@pytest.mark.parametrize("query, expected", [
    ("documents required for a stolen car claim", "DOC-2"),
    ("claim reported late, weeks after the accident", "DOC-1"),
    ("incident happened before the policy started", "COV-1"),
    ("maximum payout for medical expenses", "LIM-3"),
    ("vehicle claim higher than what the car is worth", "LIM-2"),
    ("injury claim with zero bodily injuries, is that a contradiction", "DEF-2"),
    ("no witnesses in a multi-car crash", "DOC-4"),
])
def test_retrieval_finds_right_rule_in_top_3(query, expected):
    hits = [r["rule_id"] for r in search_policy(query, k=3)["results"]]
    assert expected in hits, (query, hits)
