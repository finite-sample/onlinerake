"""Verify both variance estimators against independent public refits."""

from statistics import variance

import numpy as np
import pytest

import onlinerake as rake


def _fit(indices):
    model = rake.LinearOutcomeModel().fit(
        np.array([[0.0], [1.0], [0.0], [1.0]]), np.array([0.0, 1.0, 0.0, 1.0])
    )
    targets = rake.ModelAssistedTargets(
        demographic_targets=rake.Targets(female=0.5), prediction_targets={"pred": 0.5}
    )
    fit = rake.ModelAssistedRaker(targets, model, feature_names_in_obs=["female"])
    for i in indices:
        fit.partial_fit({"female": float(i % 3 == 0)}, outcome=float(i % 5))
    return fit


@pytest.mark.parametrize(
    "count", [2.9, 2.0, "3", True, np.bool_(True), np.nan, np.inf, np.array([2])]
)
def test_all_entry_points_reject_non_integer_counts(count):
    fit = _fit([])
    for func, args in [
        (rake.resolve_replication_method, ("auto", 250)),
        (rake.estimate_margin_variance, (fit, "female")),
        (rake.estimate_margin_std_error, (fit, "female")),
        (rake.margin_calibration, (fit,)),
        (rake.model_assisted_variance, (fit,)),
        (rake.model_assisted_std_error, (fit,)),
        (rake.model_assisted_confidence_interval, (fit,)),
    ]:
        with pytest.raises(ValueError, match="n_replicates"):
            func(*args, n_replicates=count)


@pytest.mark.parametrize("method", ["random_groups", "jackknife"])
@pytest.mark.parametrize("n", [15, 16])
def test_public_refits_match_both_variances(method, n):
    groups = 3
    labels = [i % groups for i in range(n)]
    np.random.default_rng(42).shuffle(labels)
    fits = [
        _fit(
            [
                i
                for i, label in enumerate(labels)
                if (label == group) == (method == "random_groups")
            ]
        )
        for group in range(groups)
    ]
    full = _fit(range(n))
    for values, actual in [
        (
            [f.margins["female"] for f in fits],
            rake.estimate_margin_variance(full, "female", method, groups, 42),
        ),
        (
            [f.model_assisted_estimate for f in fits],
            rake.model_assisted_variance(full, method, groups, 42),
        ),
    ]:
        # Jackknife pseudovalues put the deleted groups on the full-sample scale.
        if method == "jackknife":
            values = [groups * np.mean(values) - (groups - 1) * v for v in values]
        expected = variance(values) / groups
        assert expected > 0
        assert actual == pytest.approx(expected, rel=1e-10, abs=1e-15)


@pytest.mark.parametrize("n", [0, 1, 5])
def test_calibration_reports_actual_refits(n):
    rows = rake.margin_calibration(_fit(range(n)), n_replicates=np.int64(10), seed=5)
    info = rows[0].replication
    assert info.seed == 5
    assert info.requested_method == "auto"
    assert info.requested_groups == 10
    assert info.groups == (n if n >= 2 else 0)
    assert info.method == ("jackknife" if n >= 2 else None)
    assert np.isfinite(rows[0].std_error) == (n >= 2)


@pytest.mark.parametrize("n", [-1, 1.5, np.inf, True])
def test_resolver_rejects_invalid_observation_counts(n):
    with pytest.raises(ValueError, match="n_observations"):
        rake.resolve_replication_method("auto", n, 10)


def test_report_identifies_the_explicit_scheme_and_reproduces_the_error():
    fit = _fit(range(16))
    row = rake.margin_calibration(fit, method="random_groups", n_replicates=3, seed=42)[
        0
    ]
    info = row.replication
    assert info.method == info.requested_method == "random_groups"
    assert row.std_error > 0
    assert row.std_error == rake.estimate_margin_std_error(
        fit, row.feature, info.method, info.groups, info.seed
    )


@pytest.mark.parametrize("seed", [None, -1, True, 1.5, np.random.default_rng(1)])
@pytest.mark.parametrize("n", [0, 16])
def test_seed_must_be_replayable(seed, n):
    fit = _fit(range(n))
    for func in (rake.margin_calibration, rake.model_assisted_variance):
        with pytest.raises(ValueError, match="seed"):
            func(fit, seed=seed)
