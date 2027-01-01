# FitTheSigma: notes for coding agents

Open-source desktop app for data analysis and figures (Python, PySide6). Read `docs/status.md` for where the work stands,
`docs/architecture.md` for how it is built, `CONTRIBUTING.md` for recipes and rules.

## Commands

On Windows the environment is `.venv/Scripts/`, elsewhere `.venv/bin/`.

```
python -m pytest -q -n 4                         # everything, about 10 s
python -m pytest -q tests/test_ui.py -k fit      # part of it
ruff check src tests packaging docs
python -m fitthesigma                         # run the app
python docs/make_screenshots.py                  # redo the pictures in docs/images, without showing windows
python packaging/build.py                        # stand-alone app plus self-test, about 1.5 min
```

## Rules that are easy to break

- The interface changes the project only through `Session` methods decorated with `@command`. Pass names, not ids.
- Rows can arrive while a person works (`ui/recorder.py`): a refresh must not disturb what is being typed or selected.
- Arrays in the model are read-only. Replace them; never write into them.
- `core/`, `analysis/`, `io/` do not import Qt or `tr`. They raise `FitTheSigmaError` in plain English.
- Every new text needs an entry in every file of `locales/` (de, es, fr, it), or `tests/test_i18n.py` fails. Templates use
  `{name}`; specific ones go before general ones.
- Formulas come from files that may be hostile: extend the whitelist in `core/expressions.py` with care, never use `eval`
  on raw text, never enable pickle.
- `log` stays refused in formulas (ambiguous); write `ln` or `log10`.
- Nothing under the GPL may end up in the packages; LGPL libraries stay replaceable. `packaging/build.py` checks the contents.
- Nothing may be copied from other programs: no code, texts, icons or names. Reading their file formats is fine.
- After changing the look, render it and look at it, in light and dark, in English and Italian.
- In interface tests, context menus are caught by replacing `popup` in the module under test. Replacing `QMenu.exec` does
  not work and hangs.
- Windows closed in a loop without a running event loop are not deleted: see the fixture in `tests/test_ui.py`.

Everything in the repository is in English: code, comments, documents, examples, commits and pull requests. The only exception is
the translation of the interface (`locales/` and the installer texts). The owner writes in Italian: answer them in Italian.
