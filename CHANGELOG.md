# Changelog

## [Unreleased]

## 3.3.0 - 2027-01-02

- Require Python 3.14 or later. On earlier Python versions, use 3.2.0 if compatible.
- Minimum runtime dependencies are numpy 2.4.6, pandas 2.3.3, scipy 1.16.1.

### Fixed

- Replication requires a nonnegative integer seed. Passing `None` previously
  generated a different grouping on each call.

- Replication now requires an integer group count of at least two. Previously,
  a count like `2.9` silently selected two groups and could change the method.
  The method resolver also rejects fractional or negative observation counts.
- Margin and model-assisted variances now share the grouping and scaling code.
  The default still chooses random groups at 100 or more rows per group
  on average and the delete-a-group jackknife below that threshold.

### Added

- Each `margin_calibration()` row includes `replication` with the requested
  and actual method, group counts and seed. With fewer than two observations,
  it reports zero refits, no method and an unavailable standard error.

## [3.2.0] - 2026-10-13

### Added

- `StreamingRaker(trim=k)` caps each weight at `k` times the mean weight so
  far, as in Potter's (1990) weight trimming. Later rows absorb the trimmed
  amount through the margin penalty.

### Fixed

- `StreamingRaker` and `fit_penalized_raking` no longer depend on the units of
  design weights or continuous features. The penalty divides design weights by
  their (running) mean and each continuous feature's deviations from target by
  their root mean square. Before, expansion weights of 5,000 acted like a
  5,000-times stronger penalty and pinned weights at their lower bound.
- `StreamingRaker.partial_fit` returns weights relative to the mean design
  weight so far; `total_weight` is in the same units. The state is `p + 5`
  numbers, plus one per continuous margin. With unit design weights and binary
  margins the weights are unchanged.

## [3.1.0] - 2026-10-13

### Added

- `StreamingRaker` rakes a stream without storing it. Each arriving row gets the
  weight that minimizes its raking distance from its design weight plus a penalty
  on the running margin gap, in closed form, so memory is `p + 4` numbers for `p`
  margins and cost per row does not grow with the stream. It accepts design
  weights and tracks weighted outcome means.
- `fit_penalized_raking` minimizes the same objective over all stored rows.
- `scipy` is a runtime dependency.
- The manuscript in `ms/` derives the update and evaluates it against full-data
  and periodic IPF.

### Changed

- The documentation recommends periodic `BatchIPF` when rows can be stored and
  `StreamingRaker` when they cannot. `OnlineRakingSGD` and `OnlineRakingMWU`
  store and revisit every row.

## [3.0.0] - 2026-10-09

Online calibration now reports whether the current sample meets its targets.
A stalled fit no longer counts as converged, and new arrivals can reset the
convergence flag. This is a major release because it removes unsupported public
bound APIs and changes the learning-rate defaults.

### Upgrade from 2.0.0

- Replace `optimal_mwu_learning_rate` with `suggest_mwu_learning_rate`. The
  returned rate is a starting point for tuning, not an optimality guarantee.
- Remove calls to `theoretical_convergence_bound` and
  `mwu_convergence_analysis`. Inspect actual margin errors and weight variation;
  no numerical regret or loss certificate replaces these functions.
- `PolynomialDecayLR`, `InverseTimeDecayLR`, and `robbins_monro_schedule` now
  default to `min_lr=0.0`. Set a positive floor explicitly if desired; the
  Robbins-Monro check correctly reports that it fails square summability.
- Online `converged` means current squared margin error is at most `1e-6`,
  after `convergence_window` observations. `check_convergence(tolerance=...)`
  checks another threshold. IPF uses maximum absolute margin error instead.
- `verify_convergence_conditions` reports `inverse_local_curvature` in its
  `lipschitz` check instead of `max_safe_lr`. This local diagnostic is not a
  proven safe learning-rate bound.
- Invalid binary values, nonfinite inputs, and malformed core settings now
  raise `ValueError` instead of producing silently incorrect results.
- Development and documentation dependencies use dependency groups. After
  cloning, run `uv sync --all-groups`; use `pip install onlinerake` for runtime use.

### Fixed

- Model-assisted calibration validates scheduled rates before recording a row,
  so a rejected observation cannot contaminate later estimates.
- Both online methods and both IPF fitting paths check actual calibration error.
- MWU bounds updated log weights before exponentiation to prevent intermediate
  overflow. Weight statistics always describe the current fit.
- Weights reaching their bounds produce tuning warnings rather than proving
  target infeasibility. The feasibility helper is a marginal support screen.
- Empty incremental IPF input no longer divides by zero.
- Curvature diagnostics preserve the caller's random state and restore weights
  even when a diagnostic calculation raises an exception.
- Docstring examples include their imports. Documentation describes retained-data
  costs, supported inputs, and the differences between online and full-sample fits.

### Added

- A streaming MWU example reports calibration improvement and effective sample
  size over stationary bias, changing sampling patterns, and continuous features.
- Regression checks cover infeasible targets, drift, bounded updates, invalid
  inputs, current statistics, and independent gradient/IPF reference calculations.

### Development

- Shared CI checks lint, types, Python 3.12/3.14 tests, coverage, installed wheels,
  workflow security, and dependencies. Sphinx executes all three notebooks and
  treats warnings as errors.
- Release publication uses the existing tag-triggered PyPI trusted-publishing
  workflow. No new credentials or publication target are required.

## [2.0.0] - 2026-08-09

A major version because public API is removed. Two features that put confidence
intervals on a raked margin are gone, and the inference they were attempting now
lives on the quantity that can carry it.

### Removed
- **`diagnostics.compute_confidence_interval()`** and
  **`streaming_inference.compute_confidence_sequence()`**, along with
  `ConfidenceSequence` and `MarginEstimate`.

  R's `survey` reports a standard error of **exactly zero** for a raking
  variable, because after calibration the margin *is* the target the caller
  supplied as known. There is no sampling uncertainty about a number you
  supplied, so neither interval was estimating anything, and a better variance
  estimator would not have changed that.

  Both were also wrong on their own terms before that argument applies. The
  fixed-n interval used `p(1-p)/ESS`, the variance of an *unweighted*
  proportion, measured at 4.43x the margin's actual spread; with an honest width
  its coverage fell from 1.000 to 0.210. The sequence was documented as
  "time-uniform ... valid at all stopping times" and cited a betting
  construction it did not implement — the code was a plug-in Hoeffding-style
  boundary — and measured 0.470 anytime coverage at `OnlineRakingMWU`'s default.
- **`summarize_raking_results()` no longer takes `confidence_level`.** Its
  margin section reports calibration, which has no confidence level.
- **`fit_one`**, on both rakers. It was a bare alias for `partial_fit`, labeled
  "backward compatibility" against a 1.x that this release already breaks in
  larger ways. Two names for one method is a question every reader has to answer
  before writing a line. Use `partial_fit` — it is what sklearn calls it.

### Changed
- **`tolerance`, on the two functions that meant different things by it.**
  `analyze_convergence` now takes `loss_tolerance` (a squared-error loss,
  default 1e-6) and `check_target_feasibility` takes `margin_tolerance` (a
  distance in margin units, default 0.05). Four orders of magnitude apart under
  one name, so a value carried from one to the other was nonsense.
- **`verify_robbins_monro(T=...)` is now `n_steps`**, and
  `RobbinsMonroVerification.T_evaluated` is `n_steps_evaluated`. It was the only
  single-letter parameter in the package.
- **`n_obs` is now `n_observations` everywhere, and the observation count comes
  before the feature count everywhere.** `optimal_mwu_learning_rate` took
  `(n_obs, n_features)` while `mwu_convergence_analysis` and
  `theoretical_convergence_bound` took `(n_features, n_observations)` — the same
  pair of counts in opposite orders. Both are ints, so a positional call with
  them reversed raised nothing:
  `optimal_mwu_learning_rate(1000, 4)` gives 0.2351 and the swap gives 5.0, a
  21x different learning rate with no error and no way to notice.

  `tests/test_api_consistency.py` now asserts the convention across every public
  function — one name per concept, one order per pair, `raker` always first, and
  identical `method`/`n_replicates` defaults across all six replication entry
  points.
- **`OnlineRakingMWU` accepts `max_history`.** It subclasses `OnlineRakingSGD`,
  which has always accepted it, so the parent took a keyword the child raised
  `TypeError` for. The consistency tests assert the subclass never narrows the
  parent's surface again.
- **Every function taking a replication `method` now defaults to `"auto"`**,
  which picks jackknife when the replicate size `n/G` is below 100 and random
  groups at or above it. Random groups scales the spread among `G` disjoint
  groups by `1/(G(G-1))`, which assumes the margin's variance goes as `1/n`; its
  replicates hold `n/G` observations, which is where that assumption fails.
  Jackknife replicates hold `n(1 - 1/G)` and stay in the safe region. See the
  measurements under Known limitations.

  The rule also bounds its own cost. Both schemes are linear in `n` and
  jackknife refits roughly `9x` the rows, so jackknife gets *more* expensive
  exactly where the rule stops choosing it. Cost peaks at the threshold (0.65 s
  at n = 600) and falls after, against 8.97 s for always-jackknife at n = 4800.

### Added
- **`diagnostics.resolve_replication_method()`**, which turns `"auto"` into the
  scheme that will actually run. A default that changes with the data is harder
  to reason about than either fixed one, so it is inspectable rather than only
  documented. Passing an explicit scheme still bypasses the rule entirely.
- **`diagnostics.margin_calibration()` -> `MarginCalibration`**, reporting what
  is actually true about a raked margin: `gap = estimate - target`, which is
  exact arithmetic rather than an estimate; a replication `std_error`;
  `gap_ratio`, the gap in units of that spread; and `unclosed_fraction`, the
  share of the initial miscalibration the raker did not remove.

  `gap_ratio` carries **no absolute threshold** — at fixed calibration effort
  its numerator is flat in the stream length while its denominator falls, so it
  rises with `n` (3.26, 4.56, 7.02, 16.26 at n = 250 / 1000 / 4000 / 12000 on an
  unchanged raker). `unclosed_fraction` is the scale-free companion and does not
  move with `n`.
- **Inference for the GREG estimate**: `model_assisted_variance()`,
  `model_assisted_std_error()` and `model_assisted_confidence_interval()`.
  `ModelAssistedRaker.model_assisted_estimate` is the one genuine outcome
  estimator in the package and had no variance estimator at all. Signatures
  mirror the margin functions. The interval is conditional on the outcome model,
  which is fixed across replicates by design.
- **Replication variance** underneath both: `method="random_groups"` calibrates
  `n_replicates` disjoint groups and costs less than the original fit;
  `method="jackknife"` is delete-a-group and costs `n_replicates` full refits.
  `method="auto"` is the default and picks between them. Each replicate re-runs
  the whole calibration, which is `survey`'s own position — it refuses to
  calibrate a design after replicate weights exist.
- **CI now runs the docstring examples** (`pytest --doctest-modules onlinerake/`).

### Fixed
- **Measuring a raker's variance could change the raker.** `_unfitted_copy`
  uses `copy.copy`, which shares every non-array attribute — including
  `_lr_schedule`. The three shipped schedules are stateless, computing from the
  `t` they are handed, so nothing showed. But `LearningRateSchedule` is a public
  extension point and a stateful implementation is legal, and sharing one meant
  every replicate advanced the *parent's* schedule: on a counter-based
  schedule, one `estimate_margin_variance` call took the parent's call count
  from 31 to 301. The schedule is deep-copied now.

  `AdaptiveLR` is **not** affected — its `__call__` only reads `_current_lr`;
  the mutation lives in `update()`, which the rakers never call.

  Deep-copied rather than reset to initial state, because the protocol offers
  no general way to rebuild a schedule fresh. For the shipped schedules the two
  are identical; for a stateful custom one the replicate inherits the parent's
  current state, which the code says out loud rather than leaving implicit.
- **`OnlineRakingMWU` accepted a learning-rate schedule and never stepped it.**
  It stored the schedule and reported `uses_lr_schedule is True`, but its
  update read `self.learning_rate` directly instead of the accessor that
  advances the schedule, so the rate stayed at its initial value for the whole
  stream where the parent's decayed 5.0 → 0.65 over thirty observations. The
  weights it produced were a constant-rate run's. The consequence reached the
  diagnostics: `analyze_convergence` reads the schedule, so it certified
  Robbins-Monro compliance for a raker that was not running one — and this
  package documents constant rates as *not* satisfying Robbins-Monro. Found by
  the API-consistency test comparing annotations, not by a behavioral test.
- **`OnlineRakingMWU` narrowed two of its parent's annotations.**
  `max_history` was `int` against the parent's `int | None`, and
  `learning_rate` was `float` against `float | LearningRateSchedule`. Runtime
  accepted both, so only a type-checked caller saw the narrower surface. The
  consistency suite now compares annotations, not just parameter names.
- **`path_contribution_pct` reported 0% when it was unestimable.** Below two
  permutations the order component is `nan`, and the percentage came back `0` —
  a confident claim that arrival order does not matter, made precisely where
  nothing was measured. It is `nan` now. Same defect as the n<2 zero-width
  interval, in a different place.
- **`model_assisted_confidence_interval` validated its arguments only when it
  had data.** The standard error was computed first and the function returned
  early on a non-finite one, so `_z_score` — the only thing checking
  `confidence_level` — was skipped below two observations.
  `confidence_level=2` raised at n=5 and returned `(nan, nan)` at n=1. Whether
  an argument is legal no longer depends on the sample size.
- **`random_groups` assigned replicates by arrival index**, so any period in
  the stream sharing a factor with the group count collapsed into one
  replicate. Measured on a stream where every tenth observation is positive,
  with the default ten groups: the old `arange(n) % groups` put all 40
  positives in group 0 and none in the other nine, and reported a variance of
  1.0e-2 against 1.4e-4 to 2.1e-3 for randomized assignments. It was measuring
  the index pattern, under a scheme named "random". Grouping is now balanced
  and randomized, with a `seed` on all six replication entry points so the
  answer stays reproducible and the caller can test how much it depends on the
  grouping. `estimate_margin_std_error` accepted `seed` and dropped it on the
  way through; pyright caught that.

  **This moved the numbers behind the `"auto"` threshold, and the docstring now
  says so.** The old table was measured under systematic grouping and showed
  `random_groups` climbing 0.838 → 0.923 → 0.958 with `n/G`, which read as an
  understatement decaying to about 5% by the threshold. Re-measured under
  randomized grouping it does not climb — 0.919, 0.900, 0.929 — and jackknife
  is no longer within noise of 1.0 at the larger sizes either. What survives is
  the paired gap, which still shrinks with `n/G` (+11.7%, +6.0%, +3.5% at 6.5,
  5.0 and 3.6 sigma), and that is what the rule keys on. `AUTO_REPLICATE_SIZE`
  is now documented as a judgment about where the choice stops mattering, not a
  point where either scheme becomes correct.
- **`estimate_path_dependent_variance` reported something other than path
  dependence.** Its `path_variance` was the variance of the margin over the
  last ten `history` entries — ten points on a single path at ten different
  sample sizes, serially dependent and still converging. Against the quantity
  the name promises (refit the same observations in shuffled arrival orders) it
  came to 0.08, 0.04 and 0.02 of it at n = 200, 400, 800: understating order
  dependence more than tenfold and getting worse as the stream grew, because a
  converging path flattens while genuine order-dependence does not. It now
  refits `n_permutations` shuffled orders. On a 300-observation stream order
  dependence is 40% of the total, where the old statistic reported about 6%.
  The two components are still summed on an independence assumption, which the
  docstring now states rather than implies.
- **Two of the five bundled examples were broken, and nothing ran them.**
  `recommendation_balancing.py` passed `n_steps=` to a raker whose parameter is
  `n_sgd_steps` — a `TypeError` that predates this release.
  `kl_ipf_comparison.py` used the keyword this release renamed.
  `ad_targeting_calibration.py` applied a `gap_ratio < 1` "arrived" cutoff, the
  exact threshold withdrawn from `MarginCalibration` for rising with `n` on an
  unchanged raker; it now reports `gap_ratio` without a threshold and judges
  convergence with `unclosed_fraction`. CI runs all five examples now — 5.4
  seconds for the set.
- **Replicates refitted a different estimator than the one they were measuring,
  for two supported `ModelAssistedRaker` configurations.** Both replicate paths
  rebuilt each observation from the demographic feature row, which is not the
  whole observation for this subclass.

  When `feature_names_in_obs` named a covariate that is not a calibration
  target, that covariate existed nowhere else on the raker, so every replicate
  fed the model **zero** in its place and predicted from a different design.
  And `_refit_margins` replayed no outcomes at all, so with `residual_weight >
  0` the residual penalty — which is conditioned on an outcome being present —
  silently switched off.

  Neither failed loudly. The replicate calibrated, returned a plausible number,
  and `model_assisted_variance`, `model_assisted_std_error`,
  `model_assisted_confidence_interval`, `estimate_margin_variance` and
  `margin_calibration` reported the spread of an estimator the caller never
  fitted. Measured on a 60-observation stream: the full-index GREG replicate
  returned 1.4710 against the parent's 0.3508, and full-index margins returned
  0.515/0.551 against the parent's 0.0006/0.0009.

  The raker now stores the model's own inputs, and both paths go through a new
  `_replay` hook that reconstructs the original `partial_fit` call. The tests
  assert the invariant that makes replication meaningful at all: **a replicate
  over every index must reproduce the parent exactly.** Found by the release's
  Codex review, not by the suite — the existing tests never used a model input
  outside the target set or a non-zero `residual_weight`.
- **22 of the package's docstring examples did not run.** Nothing had ever
  executed them — there was no `--doctest-modules` in the config, in CI, or in
  the test suite. They failed on undefined names (`stream`, `raker`, `data`,
  `X_train`), on `>>> print(...)` lines with no expected output, on
  `from sklearn.linear_model import LogisticRegression` in a package that does
  not depend on scikit-learn, and — in `Targets` — on an example that raised
  `KeyError('owns_car')` because an earlier line had rebound the variable. All
  41 now run in CI.

  Rewriting them turned up claims worth pinning rather than merely restoring:
  `partial_fit_batch` is asserted to give weights bit-identical to feeding the
  same observations one at a time, `weights` is asserted to return a copy,
  `OutcomeModel` is checked against a class that does *not* satisfy it, and
  `BatchIPF` is shown landing exactly on its targets where the streaming raker
  only approaches them.
- **`run_sensitivity_analysis(seeds=...)` did nothing but multiply the grid and
  stomp the caller's global RNG.** It called `np.random.seed(seed)` on every
  cell, but nothing in the raking is random — running the same grid under
  `seeds=[42]` and `seeds=[7]` gives results that differ only in the recorded
  seed value. The parameter is removed and the `np.random.seed` call with it; a
  library should not reseed the global NumPy generator as a side effect.
- **The sensitivity sweep named its parameter `n_steps`, the rakers call it
  `n_sgd_steps`.** `best_params` could not be handed back to a raker without
  translation. Renamed throughout — `n_steps_values` is now `n_sgd_steps_values`
  and the report keys match the raker's arguments, so
  `OnlineRakingSGD(targets, **report.best_params)` works. That construction is
  now asserted in both a test and a doctest.
- **The package docstring's performance claims were false.** It advertised
  "Performance independent of number of observations" and "3000-6000
  observations per second". `partial_fit` rewrites all `n` accumulated weights
  and the gradient is itself O(n), so per-observation cost is
  Θ(n · `n_sgd_steps`) and a pass is quadratic in the stream length — measured
  104 µs/obs at n=2,500 rising to 645 µs/obs at n=40,000, fitted exponent 1.66
  on total time. The throughput figure was real only at an unstated small `n`.
  Replaced with the complexity, the measurements, and the `n` each was taken at.
- **`_z_score()` returned the 95% multiplier for any level outside a
  three-entry table.** It fell through to a `scipy` import, and scipy is not a
  dependency of this package, so `except ImportError` returned `Z_SCORES[0.95]`.
  Asking for an 80% interval silently produced a 95% one. Now
  `statistics.NormalDist().inv_cdf`, which is standard library and exact, with a
  range check.
- **A variance of `0.0` below two observations produced a zero-width 95%
  interval** from a single draw. Now `nan`, which is what an unestimable
  variance is. Two tests had asserted the `0.0` and so encoded the defect.
- `estimate_path_dependent_variance()` carried the same `p(1-p)/ESS` and now
  uses the replication variance.
- CI ran four test files never at all — `test_new_features`,
  `test_theoretical_features`, `test_model_assisted`, `test_mwu_ipf_equivalence`
  — because the step named files explicitly. It now runs the directory.

### Known limitations
- The raked margin's variance does not scale as `1/n`: at a sample size of 80
  its spread is 0.72 of what `1/n` predicts from the spread at 800, rising to
  1.00 by 800 (120 replicates per cell). At small sample sizes the margin is
  pinned tighter to the target, because fewer observations satisfy the same
  constraints. The random-groups scaling assumes `1/n` and its replicates are
  `n/G`, so it sits in the region where the assumption fails; jackknife
  replicates are `n(1 - 1/G)` and do not.

  Measured against the margin's own spread over 500-600 streams, with each
  scheme paired on 120 identical further streams, `random_groups` understates by
  an amount governed by `n/G` while jackknife is within noise of the truth
  throughout:

  | n | n/G | random_groups | jackknife | paired jk - rg |
  |---|---|---|---|---|
  | 300 | 30 | 0.838 [0.802, 0.875] | 0.959 [0.920, 0.999] | +14.4% |
  | 600 | 60 | 0.923 [0.871, 0.974] | 0.997 [0.940, 1.055] | +8.1% |
  | 1200 | 120 | 0.958 [0.920, 0.997] | 0.995 [0.954, 1.037] | +3.9% |

  **The size of the gap is specific to the process it was measured on.** On a
  three-margin population under logistic selection the same paired comparison at
  n=300 gives +9.3% rather than +14.4%, with random groups at 0.944 of the
  observed spread and jackknife at 1.032. The direction and the ordering hold in
  both; the magnitude does not transfer, which is why
  `resolve_replication_method` documents the rule as a default rather than a law
  and why `AUTO_REPLICATE_SIZE` is a judgment rather than a derived constant.
- The calibration gap itself is the raker's tracking lag under a fixed-gain
  update and scales as `1 / (learning_rate * n_sgd_steps)`. A decaying
  Robbins-Monro schedule makes it *worse*, not better, because a shrinking step
  cannot track a target that moves as new observations arrive.

## [1.4.0] - 2026-03-30

### Added
- KL divergence tracking for OnlineRakingSGD and OnlineRakingMWU (`track_kl_divergence` parameter)
- `kl_divergence_weights()` - compute KL divergence between weight distributions
- `total_variation_weights()` - compute total variation distance
- `symmetric_kl_divergence()` - symmetric KL measure
- `compare_to_ipf()` - compare streaming raker to batch IPF solution
- `optimal_mwu_learning_rate()` - learning rate guidance for IPF-matching
- `IPFComparison` dataclass for IPF comparison results
- New example: `examples/kl_ipf_comparison.py` demonstrating KL tracking and IPF comparison
- Comprehensive tests for MWU-IPF equivalence

### Changed
- OnlineRakingMWU inherits `track_kl_divergence` from OnlineRakingSGD

## [1.3.0] - 2026-03-26

### Added
- **Continuous covariate support**: Target means with `(value, "mean")` syntax
- Learning rate schedules: Robbins-Monro, polynomial decay, inverse time (`learning_rate` module)
- Comprehensive diagnostics module: feasibility checks, variance estimation, design effects
- Streaming inference tools: confidence sequences, path-dependent variance estimation
- Sensitivity analysis module for robustness testing
- `BatchIPF` for batch raking comparison
- Convergence analysis with theoretical bounds

### Changed
- Feature storage uses float64 (supports continuous values)
- `BatchIPF` raises informative error for continuous features
- Reorganized scripts directory structure (`scripts/eval/`, `scripts/figures/`)
- `verify_robbins_monro()` now uses analytical verification for known schedule types (ConstantLR, PolynomialDecayLR, InverseTimeDecayLR) with mathematical proofs; falls back to numerical estimation with clear disclaimers for custom schedules

### Fixed
- `StreamingEstimator.partial_fit()` now correctly tracks retroactive weight changes (was comparing current weights to themselves)

## [1.2.0] - 2025-01-XX

### Added
- Interactive Jupyter notebooks with comprehensive examples and visualizations
- Enhanced documentation with step-by-step tutorials

### Changed
- Migrated examples from Python scripts to interactive notebooks
- Streamlined documentation structure focused on usage

### Removed
- Static example scripts in favor of interactive notebooks

## [1.0.0] - 2024-XX-XX

### Added
- Complete rewrite with breaking API changes
- General binary feature support (not limited to demographics)
- Performance improvements with 10x speed boost
- Google-style docstrings and modern type hints
- Comprehensive test suite with 26+ test cases
- Advanced diagnostics and monitoring capabilities

### Changed
- Breaking: Removed hardcoded demographic features
- Breaking: New Targets API for general features
- Enhanced numerical stability and convergence detection
- Improved weight distribution analysis

### Removed
- Hardcoded demographic assumptions
- Legacy API patterns
