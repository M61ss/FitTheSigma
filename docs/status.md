# Project status

Updated on 1 January 2027. Version 0.1.0 is the first one published. After it: instruments, surfaces in space, ANOVA, dragging
columns, cursors saved with the project, French, German and Spanish (see *Unreleased* in the [changelog](../CHANGELOG.md)).

**The app is complete for a first version**: it starts, installs on Windows, and has a guide and tests. To understand the code
start from [architecture.md](architecture.md); for the commands, from [CLAUDE.md](../CLAUDE.md) or
[CONTRIBUTING](../CONTRIBUTING.md).

## Goal

An open-source app for data analysis and figures: modern, fast, installable. First use case: the physics lab (uncertainties, weighted
fits, figures for reports).

## Verified

- All tests on Windows, macOS and Linux with Python 3.14, and on Linux with Python 3.11, the declared minimum. They cover
  calculations, files, drawing, interface, translations and the examples in the guide.
- The release workflow, started by hand: it builds the packages for the three systems, and each passes its self-test.
- Licences: every text is in the packages, and nothing in them is under the GPL (except the PyInstaller bootloader, which has
  an exception for this use).
- Windows installer: installation, self-test of the installed app, and removal without leftovers.
- The look, checked on screenshots: light and dark, in English and Italian. The new parts also in French, German and Spanish.
- ANOVA against the certified values of NIST, and the comparisons two by two against R.
- Hostile and damaged files, and a program that clicks and types at random in the window: what they found is fixed and has tests.
- Every fit function finds the right parameters again from its own guess, whatever the units.

## Never tried

- The app used by a person on macOS and Linux.
- A real instrument. Acquisition is tested against a server on the same computer, a serial line that leads back to itself and
  PyVISA-py over the network; never on a real serial port, USB or GPIB.
- Dragging columns with a real mouse: the tests send the events of Qt.
- French, German and Spanish read by someone who speaks them.

## To publish a version

1. Update `__version__` in `src/fitthesigma/__init__.py` and `CHANGELOG.md`, and merge.
2. Push the tag `vX.Y.Z`, the same as `__version__`: it prepares a draft release with packages and checksums.
3. Check the draft and publish it by hand.

The packages are not signed: Windows and macOS show a warning. Signing needs paid certificates.

## Ideas for later

- Continuing a measurement in the same table.
- Two-way ANOVA.
- Signed packages for Windows and macOS.

## Decisions

- Python + Qt, not Rust: heavy calculations and drawing are already compiled code, and scripts need Python.
- `log` is refused in formulas because it is ambiguous: write `ln` or `log10`.
- Arrays are immutable: a change replaces them, so undo shares them without copying.
- Everything in the repository is in English: code, comments, documents, commits. The only exception is the translation of the
  interface: `locales/` and the texts of the installers.
- Surfaces are drawn with `QPainter`, without OpenGL: they export as vectors like the other figures.
- Measured rows are not undo steps, and undo never removes them.
- Scripts inside a project never start by themselves when it is opened.
