# Contributing

Thank you for helping. Bug reports, data files that are read badly, translations, documentation and code are all
welcome. Please write in English. Everyone is expected to follow the [code of conduct](CODE_OF_CONDUCT.md).

- [Reporting a problem](#reporting-a-problem)
- [Setting up](#setting-up)
- [How the code is organised](#how-the-code-is-organised)
- [Recipes](#recipes)
- [Rules for the code](#rules-for-the-code)
- [Tests](#tests)
- [Pull requests](#pull-requests)
- [Releases](#releases)

## Reporting a problem

[Open an issue](https://github.com/M61ss/FitTheSigma/issues/new/choose) with the steps to repeat it and, if you
can, a small file that shows it. Issues are public: remove private data first. Report security problems
[privately](SECURITY.md).

If you want to write a large feature, open an issue before starting, so that we can agree on the shape of it. Small
fixes need no issue.

## Setting up

You need Git and Python 3.11 or later.

```sh
git clone https://github.com/M61ss/FitTheSigma.git
cd FitTheSigma
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` elsewhere, then:

```sh
pip install -e .[dev]
python -m fitthesigma          # start the app
python -m pytest -n auto          # run the tests, about 10 seconds
ruff check src tests packaging docs
```

On Linux, Qt may also need `libegl1 libxkbcommon0 libdbus-1-3 libxcb-cursor0`.

## How the code is organised

```
src/fitthesigma/
  core/       data model, formulas, undo, project files. No Qt, no interface
  analysis/   fit functions, least squares, operations, results in words
  io/         reading and writing data files
  plotting/   from a Graph to a drawing, the same on screen and in every export
  session.py  every command of the app, for the interface and for scripts
  ui/         windows, panels, dialogs
  locales/    translations
```

Each layer uses only those above it in this list. The path of an action:

```
click in ui/  ->  Session method (@command)  ->  Project.edit (one undo step)  ->  notify  ->  views redraw
```

So the interface never changes the project directly: it calls a `Session` method, which scripts can call too. This is
what makes undo, the history and scripts work for every feature without extra code.
[docs/architecture.md](docs/architecture.md) explains each part and the reasons behind it.

## Recipes

**A fit function.** Add an entry to `CATALOGUE` in `analysis/models.py`: formula, parameters, function and a way to guess
the starting values. It appears in the panel and in `sp.fit` by itself. Add it to the guide. `tests/test_fitting.py`
checks that every function finds its own parameters again.

**An analysis operation.** Write a function that takes `Data` and options and returns `Output` in `analysis/operations.py`,
and register it with `@operation`. Menu, form and `sp.analyze` come from the declaration. Test it against a known result.
Operations on matrices work the same way, in `analysis/matrices.py`.

**A file format.** Add a reader in `io/readers.py` that returns `Loaded` tables or matrices and register its extension in
`FILTERS` (the file dialog) and in `read` (which reader to use). Never load formats that can run code, such as pickle. Add a test that writes and reads a small file.

**A command.** Add a method with `@command("Undo label")` to `Session`. Take names, not internal ids, so that the line in
the history can be read and run again. Raise `FitTheSigmaError` with a sentence that says what to do.

**A language.** Copy `locales/it.py`, translate the values, and add the language to `LANGUAGES` in `i18n.py` and to
`packaging/windows.iss`. Words that stay the same go in `ALSO` in `tests/test_i18n.py`. French, German and Spanish were written
without a native speaker: corrections to single sentences are very welcome.

**A new text.** It needs a translation in every file of `locales/`, or the tests fail.

## Rules for the code

- Readable before clever. Short functions, full words for names, comments for the reasons and not for what the code says.
- Line length up to 130 where it helps; `ruff` checks the rest.
- Values computed by the app are looked at by people who trust them. A new calculation needs a test against a published
  value, an independent program or an exact result.
- Text for people is plain English, wrapped in `tr("…")` in the interface. Core code raises plain English errors, and the
  interface translates them.
- Arrays in the model are read-only and are replaced, never changed in place: undo shares them.
- New dependencies need a good reason, and a licence compatible with distribution of the app. List them in
  `THIRD_PARTY_NOTICES.md` and in `packaging/fitthesigma.spec`. Nothing under the GPL can go into the packages: `build.py` checks
  their contents.
- Ideas from other programs are fine. Do not copy their code, texts, icons or documentation.

## Tests

`python -m pytest -n auto` runs all of them without showing windows. Interface tests press real keys and buttons
(`tests/test_ui.py`). Others check that every text is translated and that the code in the guide runs.

A bug fix comes with a test that fails without it.

## Pull requests

1. Make a branch from `main`: `git switch -c short-name`.
2. Keep it to one subject. Two unrelated fixes are two pull requests.
3. Commit messages say what changes for the person using the app: "Keep excluded points when sorting".
4. Add a line to `CHANGELOG.md` under *Unreleased* if users will notice.
5. Open the pull request and fill in the template. The tests run on Windows, macOS and Linux.

A maintainer reviews it, may ask for changes, and merges it when the tests pass. By contributing you agree that your work
is released under the [MIT licence](LICENSE).

AI tools may be used, but you answer for what you submit: read it, run it, and be able to explain it.

## Releases

For maintainers:

1. Set `__version__` in `src/fitthesigma/__init__.py`, following [semantic versioning](https://semver.org).
2. In `CHANGELOG.md`, move *Unreleased* to a heading `## [X.Y.Z] - YYYY-MM-DD`.
3. Merge to `main`, then `git tag vX.Y.Z && git push origin vX.Y.Z`.
4. The *Release* workflow tests, builds the three packages, runs each one, and prepares a draft release.
5. Install a package from the draft, open an example, then publish.

To build only for your system: `python packaging/build.py --package`.

A change to the project file that older versions cannot read needs a higher `FORMAT_VERSION` in `core/project.py` and code
to open the previous version.
