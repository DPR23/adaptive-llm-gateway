import math

import numpy as np
import numpy.typing as npt
import pytest

from llmgate.routing.drift import DriftMonitor, _null_quantile

Scores = npt.NDArray[np.float64]


def draw(rng: np.random.Generator, size: int, shift: float = 0.0) -> Scores:
    """Skewed scores in (0, 1); ``shift`` moves them by that many SDs on the logit scale."""
    logits = rng.normal(-1.2 + shift, 1.0, size)
    return np.asarray(1 / (1 + np.exp(-logits)))


def fill(monitor: DriftMonitor, scores: Scores) -> float:
    for score in scores.tolist():
        monitor.observe(score)
    value = monitor.psi()
    assert value is not None
    return value


def test_psi_matches_a_hand_computed_value() -> None:
    # Edges 1..9 with 10% of the reference in each bin; live scores are all in the last bin.
    monitor = DriftMonitor([float(i % 10) for i in range(100)], window=9)
    value = fill(monitor, np.full(9, 9.5))
    # Smoothed shares: (9 + 0.1) / 10 = 0.91 in one bin, 0.1 / 10 = 0.01 in the other nine.
    expected = 0.81 * math.log(9.1) + 9 * -0.09 * math.log(0.1)
    assert value == pytest.approx(expected)


def test_none_until_the_window_is_full() -> None:
    monitor = DriftMonitor([0.1, 0.2, 0.3], window=5)
    for _ in range(4):
        monitor.observe(0.2)
        assert monitor.psi() is None
    monitor.observe(0.2)
    assert monitor.psi() is not None


def test_only_the_last_window_counts() -> None:
    rng = np.random.default_rng(3)
    reference, live = draw(rng, 2000), draw(rng, 500)
    fresh, used = DriftMonitor(reference, window=500), DriftMonitor(reference, window=500)
    fill(used, draw(rng, 1300, shift=3.0))
    assert fill(used, live) == fill(fresh, live)


def test_tied_scores_share_a_bin_and_are_not_drift() -> None:
    # Half the reference is one value, as isotonic calibration produces: five quantiles tie.
    reference = [0.2] * 500 + [i / 1000 for i in range(300, 800)]
    monitor = DriftMonitor(reference, window=1000)
    assert fill(monitor, np.array(reference)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("live", [0.0, 0.999])
def test_scores_outside_the_reference_range_are_drift(live: float) -> None:
    monitor = DriftMonitor(np.linspace(0.3, 0.6, 1000).tolist(), window=200)
    value = fill(monitor, np.full(200, live))
    assert math.isfinite(value)
    assert value > monitor.alert_threshold


def test_constant_reference_is_refused() -> None:
    with pytest.raises(ValueError, match="more than one distinct"):
        DriftMonitor([0.5] * 100)


def test_null_simulation_supports_the_documented_noise_floor() -> None:
    rng = np.random.default_rng(4)
    monitors = [DriftMonitor(draw(rng, 3000), window=1000) for _ in range(1500)]
    values = np.array([fill(monitor, draw(rng, 1000)) for monitor in monitors])
    threshold = monitors[0].alert_threshold
    print(f"null: mean {values.mean():.4f}, p99 {np.quantile(values, 0.99):.4f}, {threshold=:.4f}")
    noise = 1 / 1000 + 1 / 3000
    # Mean and 0.99 quantile (21.67) of chi-square with 9 degrees of freedom.
    assert values.mean() == pytest.approx(9 * noise, rel=0.05)
    assert np.quantile(values, 0.99) == pytest.approx(21.67 * noise, rel=0.1)
    # The bias is why zero is the wrong expectation: no run without drift comes near it.
    assert values.min() > 0
    assert (values > threshold).mean() <= 0.002


def test_a_stored_histogram_works_as_the_reference() -> None:
    # The artifact keeps 50 equal-width bins, not scores. Placing each score on the lower edge of
    # its bin loses nothing here, because the monitor's bins also start at an observed value.
    rng = np.random.default_rng(9)
    counts, edges = np.histogram(draw(rng, 3000), bins=50, range=(0, 1))
    reference = np.repeat(edges[:-1], counts).tolist()
    monitors = [DriftMonitor(reference, window=1000) for _ in range(300)]
    threshold = monitors[0].alert_threshold
    quiet = np.array([fill(monitor, draw(rng, 1000)) for monitor in monitors])
    shifted = np.array([fill(monitor, draw(rng, 1000, shift=0.4)) for monitor in monitors])
    print(
        f"50-bin reference: null mean {quiet.mean():.4f}, max {quiet.max():.4f}, {threshold=:.4f}"
    )
    print(f"0.4 SD shift: {(shifted > threshold).mean():.3f} above threshold")
    assert (quiet > threshold).mean() <= 0.01
    assert (shifted > threshold).mean() > 0.95


def test_reading_psi_continuously_needs_more_than_a_one_look_quantile() -> None:
    rng = np.random.default_rng(6)
    streams = 40
    one_look = _null_quantile(10, 1000, 3000, 0.999)
    alarmed = {"0.999 quantile": 0, "alert_threshold": 0}
    for _ in range(streams):
        monitor = DriftMonitor(draw(rng, 3000), window=1000)
        peak = 0.0
        for i, score in enumerate(draw(rng, 100_000).tolist()):
            monitor.observe(score)
            if i % 10 == 0:
                peak = max(peak, monitor.psi() or 0.0)
        alarmed["0.999 quantile"] += peak > one_look
        alarmed["alert_threshold"] += peak > monitor.alert_threshold
    print(f"streams of 100,000 requests with a false alarm, out of {streams}: {alarmed}")
    assert alarmed["0.999 quantile"] > streams * 0.3
    assert alarmed["alert_threshold"] < streams * 0.25


def test_folklore_cutoff_is_wrong_at_both_ends() -> None:
    rng = np.random.default_rng(5)
    reference = draw(rng, 3000)
    small = [fill(DriftMonitor(reference, window=100), draw(rng, 100)) for _ in range(1000)]
    # At n=100, "PSI above 0.1 means drift" is wrong for a large share of drift-free windows.
    assert np.mean(np.array(small) > 0.1) > 0.3
    # At n=1000 it misses a shift that the noise-based threshold finds.
    monitors = [DriftMonitor(reference, window=1000) for _ in range(200)]
    shifted = np.array([fill(monitor, draw(rng, 1000, shift=0.25)) for monitor in monitors])
    print(f"0.25 SD shift: {(shifted > monitors[0].alert_threshold).mean():.3f} above threshold")
    print(f"0.25 SD shift: {(shifted > 0.1).mean():.3f} above 0.1")
    assert (shifted > monitors[0].alert_threshold).mean() > 0.75
    assert (shifted > 0.1).mean() < 0.2
