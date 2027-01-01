"""Safe evaluation of the formulas typed in tables, fits and the uncertainty calculator.

Formulas are stored in project files and recalculated when a project is opened, so
they must never be able to run arbitrary code. Text is parsed to an AST and every
node is checked against a whitelist before anything is evaluated.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy  # its parts are loaded when first used, which keeps the start of the app quick

from fitthesigma.core.errors import FitTheSigmaError


class ExpressionError(FitTheSigmaError):
    pass


def _min(*args):
    return np.nanmin(args[0]) if len(args) == 1 else np.minimum.reduce(np.broadcast_arrays(*args))


def _max(*args):
    return np.nanmax(args[0]) if len(args) == 1 else np.maximum.reduce(np.broadcast_arrays(*args))


def _diff(a):
    a = np.asarray(a, float)
    return np.concatenate([[np.nan], np.diff(a)]) if a.ndim else np.nan


def _where(condition, a, b):
    return np.where(condition, a, b)


# Functions that act on each row independently: uncertainties can be propagated through them.
ELEMENTWISE: dict[str, Callable] = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "atan2": np.arctan2,
    "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan, "arctan2": np.arctan2,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh,
    "exp": np.exp, "ln": np.log, "log10": np.log10, "log2": np.log2,
    "sqrt": np.sqrt, "cbrt": np.cbrt, "abs": np.abs, "sign": np.sign,
    "floor": np.floor, "ceil": np.ceil, "round": lambda x, n=0: np.round(x, int(n)),
    "erf": lambda x: scipy.special.erf(x), "erfc": lambda x: scipy.special.erfc(x), "gamma": lambda x: scipy.special.gamma(x),
    "besselj": lambda n, x: scipy.special.jv(n, x), "heaviside": lambda x: np.heaviside(x, 0.5), "sinc": lambda x: np.sinc(np.asarray(x) / np.pi),
    "where": _where, "hypot": np.hypot,
    "deg": np.degrees, "rad": np.radians,
    "gauss": lambda x, mu, sigma: np.exp(-0.5 * ((x - mu) / sigma) ** 2),
    "lorentz": lambda x, x0, w: 1.0 / (1.0 + ((x - x0) / (w / 2.0)) ** 2),
}

# Functions that mix rows together.
AGGREGATE: dict[str, Callable] = {
    "mean": np.nanmean, "median": np.nanmedian, "sum": np.nansum,
    "std": lambda a: np.nanstd(a, ddof=1), "var": lambda a: np.nanvar(a, ddof=1),
    "min": _min, "max": _max,
    "cumsum": np.nancumsum, "diff": _diff,
    "gradient": lambda y, x=None: np.gradient(y) if x is None else np.gradient(y, x),
}

FUNCTIONS = {**ELEMENTWISE, **AGGREGATE}

# How to write the functions that do not take exactly one value; "..." is any number of values.
# This is checked because NumPy would use an extra argument as the place to write the result.
USAGE = {
    "atan2": "atan2(y, x)", "arctan2": "arctan2(y, x)", "hypot": "hypot(a, b)", "besselj": "besselj(n, x)",
    "where": "where(condition, a, b)", "gauss": "gauss(x, mu, sigma)", "lorentz": "lorentz(x, x0, w)",
    "round": "round(x, [decimals])", "gradient": "gradient(y, [x])", "min": "min(a, ...)", "max": "max(a, ...)",
}


def _check_count(name: str, count: int) -> None:
    usage = USAGE.get(name, f"{name}(x)")
    places = usage[usage.index("(") + 1 : -1].split(", ")
    needed = sum(p != "..." and p[0] != "[" for p in places)
    if count < needed or (count > len(places) and "..." not in places):
        raise ExpressionError(f"Wrong number of values: write {usage}")


# SI values, CODATA 2018 (exact where the SI defines them).
CONSTANTS: dict[str, float] = {
    "pi": math.pi, "e": math.e, "nan": math.nan, "inf": math.inf,
    "c_light": 299792458.0, "h_planck": 6.62607015e-34, "hbar": 1.054571817e-34,
    "e_charge": 1.602176634e-19, "k_boltz": 1.380649e-23, "N_avog": 6.02214076e23,
    "R_gas": 8.31446261815324, "g_earth": 9.80665, "G_newton": 6.67430e-11,
    "eps0": 8.8541878128e-12, "mu0": 1.25663706212e-6, "m_elec": 9.1093837015e-31,
    "m_prot": 1.67262192369e-27, "sigma_sb": 5.670374419e-8,
}

_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv, ast.BitAnd, ast.BitOr)
_UNARY = (ast.UAdd, ast.USub, ast.Invert)
_COMPARE = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
_BRACKET = re.compile(r"\[([^\[\]]+)\]")
_MAX_LENGTH = 2000


@dataclass(frozen=True)
class Expression:
    """A checked formula. ``names`` are the variables it needs, in order of appearance."""

    text: str
    names: tuple[str, ...]
    functions: frozenset[str]
    _code: object
    _placeholders: tuple[tuple[str, str], ...]

    @property
    def is_elementwise(self) -> bool:
        return not (self.functions & AGGREGATE.keys())

    def evaluate(self, variables: Mapping[str, object]):
        env = dict(CONSTANTS)
        env.update(variables)
        for placeholder, name in self._placeholders:
            if name in env:
                env[placeholder] = env[name]
        missing = [n for n in self.names if n not in env]
        if missing:
            raise ExpressionError(f"Unknown name in formula: {missing[0]}")
        # Functions win over a column of the same name only where they are called, which
        # the AST rewrite below guarantees by giving calls a private name.
        env.update({f"__f_{k}": f for k, f in FUNCTIONS.items()})
        env["__builtins__"] = {}
        try:
            with np.errstate(all="ignore"):
                result = eval(self._code, env)  # noqa: S307 - AST is whitelisted in parse()
            # Python turns (-8.0)**0.5 into a complex number; treat it like NumPy does.
            return math.nan if isinstance(result, complex) else result
        except ExpressionError:
            raise
        except (TypeError, ValueError, ArithmeticError, IndexError, MemoryError, RecursionError) as exc:
            raise ExpressionError(f"The formula cannot be calculated: {exc}") from exc


class _Checker(ast.NodeTransformer):
    def __init__(self, placeholders: dict[str, str]):
        self.placeholders = placeholders
        self.names: list[str] = []
        self.functions: set[str] = set()

    def visit(self, node):
        method = getattr(self, "visit_" + type(node).__name__, None)
        if method is None:
            raise ExpressionError(f"Not allowed in a formula: {type(node).__name__}")
        return method(node)

    def visit_Expression(self, node):
        node.body = self.visit(node.body)
        return node

    def visit_BinOp(self, node):
        if not isinstance(node.op, _BINOPS):
            raise ExpressionError("Operator not allowed in a formula")
        node.left, node.right = self.visit(node.left), self.visit(node.right)
        return node

    def visit_UnaryOp(self, node):
        if not isinstance(node.op, _UNARY):
            raise ExpressionError("Operator not allowed in a formula")
        node.operand = self.visit(node.operand)
        return node

    def visit_Compare(self, node):
        if len(node.ops) != 1 or not isinstance(node.ops[0], _COMPARE):
            raise ExpressionError("Write range conditions as (a < x) & (x < b)")
        node.left = self.visit(node.left)
        node.comparators = [self.visit(c) for c in node.comparators]
        return node

    def visit_Call(self, node):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ExpressionError("Only simple function calls such as sin(x) are allowed")
        name = node.func.id
        if name == "log":
            raise ExpressionError("log is ambiguous: write ln for the natural logarithm or log10 for base 10")
        if name not in FUNCTIONS:
            raise ExpressionError(f"Unknown function: {name}")
        _check_count(name, len(node.args))
        self.functions.add(name)
        node.args = [self.visit(a) for a in node.args]
        node.func = ast.Name(id=f"__f_{name}", ctx=ast.Load())
        return node

    def visit_Name(self, node):
        real = self.placeholders.get(node.id, node.id)
        if real.startswith("__"):
            raise ExpressionError(f"Name not allowed: {real}")
        if real not in self.names:
            self.names.append(real)
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ExpressionError("Only numbers are allowed in a formula")
        # Floats only: integer powers such as 9**9**9 would otherwise never finish.
        try:
            return ast.Constant(float(node.value))
        except OverflowError as exc:
            raise ExpressionError("Number too large") from exc


@lru_cache(maxsize=512)
def parse(text: str) -> Expression:
    """Check a formula and compile it. ``^`` means power; ``[My column]`` quotes a name."""
    source = text.strip().lstrip("=").strip()
    if not source:
        raise ExpressionError("The formula is empty")
    if len(source) > _MAX_LENGTH:
        raise ExpressionError("The formula is too long")
    placeholders: dict[str, str] = {}

    def replace(match):
        key = f"_q{len(placeholders)}_"
        placeholders[key] = match.group(1).strip()
        return f"({key})"

    source = _BRACKET.sub(replace, source).replace("^", "**").replace("·", "*").replace("−", "-")
    try:
        tree = ast.parse(source, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        raise ExpressionError(f"The formula is not complete or has a typo: {text.strip()}") from exc
    checker = _Checker(placeholders)
    try:
        tree = ast.fix_missing_locations(checker.visit(tree))
        code = compile(tree, "<formula>", "eval")
    except RecursionError as exc:
        raise ExpressionError("The formula is too deeply nested") from exc
    return Expression(text.strip(), tuple(checker.names), frozenset(checker.functions), code,
                      tuple(placeholders.items()))


def quote(name: str) -> str:
    """The way to write a column name inside a formula."""
    return name if name.isidentifier() and name not in CONSTANTS else f"[{name}]"


def rename_in_formula(formula: str, old: str, new: str) -> str:
    """Replace a variable name in a formula, leaving function calls alone."""
    def bracket(match):
        return quote(new) if match.group(1).strip() == old else match.group(0)

    parts = re.split(r"(\[[^\[\]]+\])", formula)
    for i, part in enumerate(parts):
        if part.startswith("[") and part.endswith("]"):
            parts[i] = _BRACKET.sub(bracket, part)
        elif old.isidentifier():
            parts[i] = re.sub(rf"(?<![\w.]){re.escape(old)}(?!\w)(?!\s*\()", lambda _: quote(new), part)
    return "".join(parts)


def free_parameters(expression: Expression, independent: str = "x") -> list[str]:
    """Names in a fit formula that are neither the variable nor a known constant."""
    return [n for n in expression.names if n != independent and n not in CONSTANTS]


def step_for(value, sigma):
    """Finite-difference step: small against the uncertainty, large against round-off."""
    return np.maximum(1e-3 * np.abs(sigma), 1e-10 * np.abs(value))


def propagate(func: Callable[[Mapping[str, object]], object], values: Mapping[str, object],
              sigmas: Mapping[str, object]) -> tuple[object, object, dict[str, object]]:
    """First-order propagation of independent uncertainties.

    Returns the value, its standard uncertainty, and the contribution |df/dx|*sigma of
    each variable.
    """
    center = func(values)
    total = np.zeros(np.shape(center))
    contributions: dict[str, object] = {}
    for name, sigma in sigmas.items():
        value = np.asarray(values[name], float)
        sigma = np.asarray(sigma, float)
        step = step_for(value, sigma)
        safe = np.where(step > 0, step, 1.0)
        up, down = dict(values), dict(values)
        up[name], down[name] = value + safe, value - safe
        with np.errstate(all="ignore"):
            slope = (np.asarray(func(up), float) - np.asarray(func(down), float)) / (2 * safe)
            part = np.where(sigma == 0, 0.0, np.abs(slope * sigma))
        contributions[name] = part
        total = total + part**2
    return center, np.sqrt(total), contributions
