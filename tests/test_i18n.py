"""Every text a person can read must exist in every language."""

import ast
from pathlib import Path

import pytest

import fitthesigma
from fitthesigma import i18n
from fitthesigma.analysis import models
from fitthesigma.analysis.matrices import GRID_METHODS, MATRIX_OPERATIONS
from fitthesigma.analysis.operations import OPERATIONS, Data
from fitthesigma.examples import EXAMPLES
from fitthesigma.io.readers import split_unit

ROOT = Path(fitthesigma.__file__).parent
# Names, symbols and what is not words: the same in every language.
SAME = {"OK", "|", "Hill", "Voigt", "Hann", "Hamming", "Blackman", "-", "MATLAB", "Excel", "HDF5", "NumPy", "Igor Pro", "a)",
        "W", "t", "F", "H", "χ²", "R²", "RMS", "ANOVA", "Levene", "Savitzky–Golay", "Mann–Whitney", "Kolmogorov–Smirnov",
        "Pearson r", "Spearman ρ", "dy/dx", "σ y"}
# English words that are also words of the language.
ALSO = {
    "de": {"Amplitude", "Band", "Format", "Integral", "Linear", "Matrix", "Max", "Maximum", "Maximum = 1", "Median", "Min",
           "Minimum", "Name", "Operation", "Orange", "Peaks", "Phase", "Plus", "Sigmoid", "Signal", "Test", "Version {v}"},
    "es": {"&Scripts", "Integral", "Matrices", "Panel", "Script", "Scripts"},
    "fr": {"&Scripts", "Amplitude", "Annotation", "Axes", "Console", "Diffraction", "Distance", "Figure", "Format", "Image",
           "Instrument", "Licences", "Matrices", "Max", "Maximum", "Maximum = 1", "Min", "Minimum", "Monotone (PCHIP)", "Notes",
           "Orange", "Oscillations", "Page, 150 mm", "Phase", "Plus", "Point (1.5)", "Points", "Question", "Script", "Scripts",
           "Segments", "Signal", "Surface", "Test", "Triangle", "Type", "Version {v}", "Violet"},
    "it": {"&File", "Area", "Area = 1", "Console", "File", "Fit", "Formula", "Max", "Min", "Parabola", "Script", "Slide 16:9",
           "Test", "p-value", "p-value (Pearson)", "p-value (Spearman)"},
}


def sample(node) -> str | None:
    """The text of a string or f-string, with stand-ins for the variable parts."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(p.value if isinstance(p, ast.Constant) else f"<{i}>" for i, p in enumerate(node.values))
    return None


def texts_in_loops(tree) -> set[str]:
    """Texts in ``for a, title in ((x, "Fit"), ...): ... tr(title)``, also in comprehensions."""
    found = set()
    for node in ast.walk(tree):
        loops = [node] if isinstance(node, ast.For) else getattr(node, "generators", [])
        for loop in loops:
            translated = {n.args[0].id for n in ast.walk(node) if isinstance(n, ast.Call) and n.args
                          and getattr(n.func, "id", "") == "tr" and isinstance(n.args[0], ast.Name)}
            if not isinstance(loop.iter, (ast.Tuple, ast.List)):
                continue
            targets = loop.target.elts if isinstance(loop.target, ast.Tuple) else [loop.target]
            for i, target in enumerate(targets):
                if getattr(target, "id", "") in translated:
                    for item in loop.iter.elts:
                        text = sample(item.elts[i] if isinstance(loop.target, ast.Tuple) else item)
                        if text:
                            found.add(text)
    return found


def texts_in_code() -> set[str]:
    found: set[str] = set()
    for path in ROOT.rglob("*.py"):
        if "locales" in path.parts:
            continue
        tree = ast.parse(path.read_text("utf-8"))
        found |= texts_in_loops(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            owner = getattr(getattr(node.func, "value", None), "id", "")
            args = []
            if name in ("tr", "command", "section", "complain", "translate") or name.endswith("Error") or (
                    owner == "warnings" and name == "append"):
                args = node.args[:1]
            elif name in ("_action", "a") and len(node.args) > 1:
                args = node.args[1:2]
            elif name == "add":
                args = node.args[1:2]
            elif name == "translated":
                args = [e.elts[1] for a in node.args if isinstance(a, ast.Tuple) for e in a.elts]
            for arg in args:
                for part in ast.walk(arg):  # conditional and joined expressions
                    if part is arg or isinstance(arg, (ast.IfExp, ast.BinOp)):
                        text = sample(part)
                        if text and any(ch.isalpha() for ch in text):
                            found.add(text)
    return found


def texts_in_catalogues() -> set[str]:
    import numpy as np

    from fitthesigma.analysis import report
    from fitthesigma.core.model import Fit
    from fitthesigma.ui import browser, dialogs, properties, widgets

    found = {t for title, text, _ in EXAMPLES for t in (title, text)}
    for m in [*models.CATALOGUE, models.polynomial(2), models.multi_peak("gauss", 2), models.custom("a*x")]:
        found |= {m.label, m.group}
    found |= {v[0] for v in models.PEAK_SHAPES.values()}
    x = np.arange(0, 20, 0.02)
    data = Data(x, np.sin(x) + 0.1 * np.random.default_rng(0).normal(size=len(x)), "x", "y", "s", "V", np.ones(len(x)), np.cos(x), "z",
                np.arange(len(x)) % 3, ("a", "b", "c"))
    for op in [*OPERATIONS.values(), *MATRIX_OPERATIONS.values()]:
        found |= {op.label, op.help} | {t for p in op.params for t in (p.label, p.help)}
        found |= {t for p in op.params for _, t in p.choices}
    found |= {t for _, t in GRID_METHODS}
    for op in OPERATIONS.values():
        found.add(op.group)
        out = op.run(data)
        if out.matrix:
            found |= {split_unit(v)[0] for v in (out.matrix.y_label, out.matrix.z_label)}
        if op.key == "anova":
            out.columns += op.run(data, test="kruskal").columns
            out.numbers |= op.run(data, test="kruskal").numbers
        found |= set(out.numbers) | {name for name, _, _ in out.columns if name not in ("x", "y")}
    found |= {t for _, t, _ in browser.GROUPS} | {t for _, t in dialogs.STYLE_NAMES} | set(widgets._COLOR_NAMES.values())
    found |= {t for group in dialogs.FILE_TYPES.values() for _, t in group}
    for options in (properties.LINES, properties.MARKERS, properties.SHAPES, properties.LEGENDS, properties.SIZES):
        found |= {t for _, t in options}
    for p in (0.0, 0.01, 0.5, 1.0):
        found.add(report.verdict(Fit("f", stats={"p_value": p})))
    stats = {"curves": 2, "points": 1, "dof": 1, "chi2": 1, "chi2_reduced": 1, "p_value": 1, "r2": 1, "residual_sd": 1,
             "simulated": 1, "intervals": {"tau": [1.0, 2.0]}}
    found |= {k for k, _ in report.numbers(Fit("f", stats=stats, x_origin=1.0))}
    return found - {""}


@pytest.fixture(params=[code for code in i18n.LANGUAGES if code != "en"])
def language(request):
    i18n.set_language(request.param)
    yield request.param
    i18n.set_language("en")


@pytest.fixture(scope="module")
def texts() -> set[str]:
    return texts_in_code() | texts_in_catalogues()


def test_every_text_is_translated(language, texts):
    assert sorted(t for t in texts if t not in SAME | ALSO[language] and i18n.tr(t) == t) == []


def test_no_unused_translations(language, texts):
    import re

    every = [re.sub(r"\{\w+\}|<\d+>", "@", t) for t in texts]
    unused = []
    for key in i18n._catalog:
        shape = re.compile(".+".join(re.escape(p) for p in re.split(r"\{\w+\}", key)), re.DOTALL)
        if not key.startswith("There is no ") and not any(shape.fullmatch(t) for t in every):
            unused.append(key)
    assert unused == []


def test_placeholders_match(language):
    import string

    def names(text):
        return {f for _, f, _, _ in string.Formatter().parse(text) if f is not None}

    for key, value in i18n._catalog.items():
        assert names(value) <= names(key), key
        assert value.strip() and key.count("\n") == value.count("\n"), key


def test_menus_have_different_keys(language):
    menus = [i18n.tr(t) for t in ("&File", "&Edit", "&Data", "&Graph", "&Analysis", "&Scripts", "&View", "&Help")]
    keys = [m[m.index("&") + 1].lower() for m in menus]
    assert len(set(keys)) == len(keys), menus


def test_messages_with_values_are_translated():
    i18n.set_language("it")
    assert i18n.tr('There is no table called "Prova"') == 'Non c\'è nessuna tabella chiamata "Prova"'
    assert i18n.tr("y smoothed") == "y lisciato"
    i18n.set_language("de")
    assert i18n.tr('There is no table called "Probe"') == "Es gibt keine Tabelle namens „Probe“"
    i18n.set_language("en")


def test_unknown_language_falls_back():
    i18n.set_language("xx")
    assert i18n.tr("Fit") == "Fit"
