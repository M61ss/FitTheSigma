"""Interface translations.

The English text in the code is the key. Messages with variable parts are matched against
templates, so the core can raise plain English errors and never needs to know the language.
"""

from __future__ import annotations

import importlib
import re

LANGUAGES = {"en": "English", "de": "Deutsch", "es": "Español", "fr": "Français", "it": "Italiano"}
_catalog: dict[str, str] = {}
_patterns: list[tuple[re.Pattern, str]] = []
language = "en"


def set_language(code: str) -> None:
    global language, _catalog, _patterns
    language = code if code in LANGUAGES else "en"
    _catalog = {} if language == "en" else importlib.import_module(f"fitthesigma.locales.{language}").CATALOG
    _patterns = [(_compile(key), value) for key, value in _catalog.items() if "{" in key]


def _compile(template: str) -> re.Pattern:
    parts = re.split(r"\{(\w+)\}", template)
    pattern = "".join(re.escape(p) if i % 2 == 0 else f"(?P<{p}>.*?)" for i, p in enumerate(parts))
    return re.compile(pattern, re.DOTALL)


def tr(text: str, **values) -> str:
    """Translate; ``values`` fill the {names} of the template."""
    found = _catalog.get(text)
    if found is not None:
        return found.format(**values) if values else found
    if values:
        return text.format(**values)
    for pattern, translation in _patterns:
        match = pattern.fullmatch(text)
        if match:
            return translation.format(**{k: tr(v) for k, v in match.groupdict().items()})
    return text
