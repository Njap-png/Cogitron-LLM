import json

import pytest

from cogitron.reality import RealityClaim, RealityStore


def claim(**overrides):
    values = {
        "subject": "water",
        "predicate": "boiling_point_c",
        "object": "100",
        "domain": "physics",
        "source": "NIST reference",
        "confidence": 0.99,
        "relation_type": "has_property",
    }
    values.update(overrides)
    return RealityClaim(**values)


def test_claim_requires_provenance_and_valid_confidence():
    with pytest.raises(ValueError, match="source"):
        claim(source="")
    with pytest.raises(ValueError, match="confidence"):
        claim(confidence=1.1)


def test_claim_validates_time_range():
    with pytest.raises(ValueError, match="valid_from"):
        claim(valid_from="2025-02-01", valid_to="2025-01-01")
    with pytest.raises(ValueError, match="ISO date"):
        claim(valid_from="yesterday")


def test_store_query_and_detects_overlapping_conflicts():
    store = RealityStore([
        claim(),
        claim(object="90", source="second source"),
        claim(object="80", valid_from="2020-01-01", valid_to="2020-12-31"),
    ])
    assert len(store.query(subject="water", domain="physics")) == 3
    conflicts = store.conflicts()
    assert len(conflicts) == 2
    assert conflicts[0].first.source == "NIST reference"
    assert conflicts[0].second.source == "second source"


def test_non_overlapping_time_ranges_are_not_flagged():
    store = RealityStore([
        claim(object="100", valid_to="1999-12-31"),
        claim(object="90", valid_from="2000-01-01"),
    ])
    assert store.conflicts() == []


def test_jsonl_round_trip(tmp_path):
    path = tmp_path / "reality" / "claims.jsonl"
    original = RealityStore([claim(), claim(subject="Earth", predicate="shape",
                                            object="oblate spheroid", domain="physics")])
    original.save_jsonl(path)
    loaded = RealityStore.load_jsonl(path)
    assert loaded.claims == original.claims
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0])["source"] == "NIST reference"
