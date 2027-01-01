import numpy as np
import pytest
from scipy import stats

from fitthesigma.analysis.operations import OPERATIONS, Data
from fitthesigma.core.errors import FitTheSigmaError

T = np.arange(0, 10, 0.01)
SINE = Data(T, 3 * np.sin(2 * np.pi * 5 * T) + 1, "t", "V", "s", "V")


def run(key, data, **kw):
    return OPERATIONS[key].run(data, **kw)


def test_fft_amplitude_and_units():
    out = run("fft", SINE)
    f, a = out.columns[0], out.columns[1]
    assert f[1] == "Hz"
    assert out.numbers["Main frequency"] == pytest.approx(5)
    assert a[2].max() == pytest.approx(3, rel=1e-6)


@pytest.mark.parametrize("window", ["none", "hann"])
def test_power_density_obeys_parseval(window):
    y = np.random.default_rng(0).normal(0, 2, 20000)
    f, p = (c[2] for c in run("fft", Data(np.arange(20000.0), y), output="power", window=window).columns)
    assert p.sum() * f[1] == pytest.approx(y.var(), rel=1e-6 if window == "none" else 0.03)


def test_filter_removes_the_right_component():
    y = np.sin(2 * np.pi * 1 * T) + np.sin(2 * np.pi * 20 * T)
    out = run("filter", Data(T, y), kind="lowpass", low=5).columns[1][2]
    assert out[200:-200] == pytest.approx(np.sin(2 * np.pi * T)[200:-200], abs=0.02)


def test_derivative_and_integral():
    x = np.sort(np.random.default_rng(0).uniform(0, 5, 2000))
    assert run("derivative", Data(x, x**2)).columns[1][2][5:-5] == pytest.approx(2 * x[5:-5], abs=0.02)
    assert run("integral", Data(T, 2 * T)).numbers["Area"] == pytest.approx(T[-1] ** 2)


def test_peak_position_is_finer_than_sampling():
    x = np.arange(0, 10, 0.1)
    out = run("peaks", Data(x, 4 * np.exp(-((x - 3.03) ** 2)) + np.exp(-((x - 7) ** 2))))
    assert out.columns[0][2] == pytest.approx([3.03, 7], abs=0.005)
    assert out.columns[2][2][0] == pytest.approx(2 * np.sqrt(np.log(2)), rel=0.02)


def test_baseline_under_peaks():
    x = np.linspace(0, 100, 1000)
    base = 5 + 0.05 * x
    y = base + 10 * np.exp(-((x - 50) ** 2) / 4)
    out = run("baseline", Data(x, y), stiffness=7)
    assert out.columns[2][2][50:-50] == pytest.approx(base[50:-50], abs=0.15)


def test_correlation_delay():
    y = np.random.default_rng(1).normal(size=500)
    out = run("correlate", Data(np.arange(500.0), y, second=np.roll(y, 7)))
    assert out.numbers["Delay at maximum"] == 7


def test_weighted_mean():
    out = run("weighted_mean", Data(np.arange(2.0), np.array([10.0, 11.0]), sigma=np.array([1.0, 0.5])))
    assert out.numbers["Weighted mean"] == pytest.approx(10.8)
    assert out.numbers["Uncertainty"] == pytest.approx(1 / np.sqrt(5))


def test_histogram_counts_everything():
    y = np.random.default_rng(2).normal(size=1000)
    assert run("histogram", Data(y, y)).columns[1][2].sum() == 1000
    c, p, _ = (col[2] for col in run("histogram", Data(y, y), density="density").columns)
    assert np.sum(p) * (c[1] - c[0]) == pytest.approx(1)


def test_average_and_crossings_and_ttest():
    out = run("average", Data(np.arange(10.0), np.arange(10.0)), size=5)
    assert out.columns[1][2].tolist() == [2, 7]
    assert out.columns[2][2][0] == pytest.approx(np.std(range(5), ddof=1) / np.sqrt(5))
    assert run("crossings", SINE, level=1, direction="up").numbers["Mean distance"] == pytest.approx(0.2, rel=1e-4)
    y = np.array([9.7, 9.9, 9.8, 10.0])
    assert run("t_test", Data(y, y), expected=9.81).numbers["p-value"] == stats.ttest_1samp(y, 9.81).pvalue


def test_every_operation_runs_with_defaults():
    rng = np.random.default_rng(3)
    d = Data(T, SINE.y + rng.normal(0, 0.1, len(T)), sigma=np.ones(len(T)), second=rng.normal(size=len(T)))
    for op in OPERATIONS.values():
        out = op.run(d)
        assert out.columns or out.numbers, op.key
        assert len({len(c[2]) for c in out.columns}) <= 1, op.key


def test_bad_input_is_explained():
    uneven = Data(np.array([0, 1, 5.0]), np.array([1, 2, 3.0]))
    for key, kw in [("fft", {}), ("smooth", {"window": 1}), ("smooth", {"nope": 1}), ("compare", {}),
                    ("smooth", {"method": "x"})]:
        with pytest.raises(FitTheSigmaError):
            run(key, uneven, **kw)


@pytest.mark.parametrize("value", [None, "many", float("nan"), float("inf")])
def test_options_that_are_not_numbers(value):
    for key, option in (("smooth", "window"), ("baseline", "stiffness")):
        with pytest.raises(FitTheSigmaError, match="number is needed|out of range"):
            run(key, SINE, **{option: value})


def test_welch_agrees_with_parseval():
    t = np.arange(8192) / 1000
    y = 3 * np.sin(2 * np.pi * 50 * t) + np.random.default_rng(0).normal(0, 0.5, len(t))
    out = OPERATIONS["welch"].run(Data(t, y, x_unit="s", y_unit="V"))
    f, density = out.columns[0][2], out.columns[1][2]
    assert np.sum(density) * (f[1] - f[0]) == pytest.approx(y.var(), rel=0.05)
    assert out.numbers["Main frequency"] == pytest.approx(50, abs=out.numbers["Resolution"])
    assert out.columns[1][1] == "V²/Hz"


def test_autocorrelation_finds_a_period_in_noise():
    t = np.arange(4000) * 0.01
    noise = np.random.default_rng(1).normal(0, 1, len(t))
    out = OPERATIONS["autocorrelation"].run(Data(t, np.sin(2 * np.pi * t / 0.8) + noise))
    assert out.numbers["Period"] == pytest.approx(0.8, abs=0.03) and out.columns[1][2][0] == pytest.approx(1)
    assert "Period" not in OPERATIONS["autocorrelation"].run(Data(t, t)).numbers


def test_envelope_of_a_modulated_wave():
    t = np.arange(5000) / 1000
    size = 2 + np.cos(2 * np.pi * 0.6 * t)
    out = OPERATIONS["envelope"].run(Data(t, size * np.sin(2 * np.pi * 40 * t), x_unit="s"))
    inside = slice(300, -300)
    assert out.columns[1][2][inside] == pytest.approx(size[inside], abs=0.03)
    assert out.numbers["Mean frequency"] == pytest.approx(40, rel=0.01)


def test_spectrogram_follows_a_sweep():
    t = np.arange(8000) / 1000 + 5
    y = np.sin(2 * np.pi * (50 * (t - 5) + 15 * (t - 5) ** 2))  # from 50 Hz, 30 Hz more every second
    m = OPERATIONS["spectrogram"].run(Data(t, y, "t", "V", "s", "V")).matrix
    when = m.x0 + m.dx * np.arange(m.values.shape[1])
    peak = m.y0 + m.dy * np.argmax(m.values, axis=0)
    assert peak == pytest.approx(50 + 30 * (when - 5), abs=2 * m.dy)


@pytest.mark.parametrize("key", ["welch", "autocorrelation", "envelope", "spectrogram"])
def test_signals_that_are_flat_or_short(key):
    for y in (np.zeros(50), np.arange(2.0), np.arange(5.0), np.ones(17)):
        try:
            OPERATIONS[key].run(Data(np.arange(len(y), dtype=float), y))
        except FitTheSigmaError as exc:
            assert str(exc)
