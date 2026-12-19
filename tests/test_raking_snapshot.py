"""Check reports against individual arrivals and the ordered replay."""

import json
from dataclasses import FrozenInstanceError

import pytest

from onlinerake import StreamingRaker, Targets


def test_report_is_frozen_and_replayable():
    raker = StreamingRaker(Targets(a=0.5), max_weight=1.05)
    with pytest.raises(ValueError, match="No observations"):
        raker.snapshot()
    weights = [raker.partial_fit({"a": v}) for v in [1, 1, 0]]
    snap = raker.snapshot()
    before = json.dumps(snap.to_dict(), allow_nan=False)
    assert snap.effective_sample_size == pytest.approx(
        sum(weights) ** 2 / sum(w * w for w in weights)
    )
    assert snap.upper_hits == weights.count(1.05) == 1
    assert snap.margins[0].observed == pytest.approx(sum(weights[:2]) / sum(weights))
    assert snap.margins[0].residual == pytest.approx(
        sum(weights[:2]) - 0.5 * sum(weights)
    )
    assert "63.23%" in snap.summary()
    with pytest.raises(FrozenInstanceError):
        snap.margins[0].target = 0  # type: ignore[misc]
    raker.partial_fit({"a": 0})
    assert json.dumps(snap.to_dict(), allow_nan=False) == before
    replay = StreamingRaker(Targets(a=0.5), max_weight=1.05, keep_weights=True)
    for chunk in [[1], [1, 0], [0]]:
        for value in chunk:
            replay.partial_fit({"a": value})
    assert replay.snapshot() == raker.snapshot()
    assert list(replay.weights[:3]) == weights


def test_trimming_is_separate_from_design_relative_bounds():
    raker = StreamingRaker(Targets(a=0.5), min_weight=0.99, trim=1.1)
    raker.partial_fit({"a": 1})
    raker.partial_fit({"a": 1}, design_weight=10)
    snap = raker.snapshot()
    assert (snap.lower_hits, snap.upper_hits, snap.trimmed) == (2, 0, 1)


def test_continuous_means_are_not_ranked_against_shares():
    raker = StreamingRaker(Targets(a=0.5, age=(40.0, "mean")))
    raker.partial_fit({"a": 1, "age": 60})
    snap = raker.snapshot()
    assert snap.largest_share_miss == snap.margins[0]
    assert "age: mean 60" in snap.summary()
