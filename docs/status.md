# Project status

Updated on 31 December 2026. Version 0.1.0, not published yet.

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
- The look, checked on screenshots: light and dark, in English and Italian.
- Hostile and damaged files, and a program that clicks and types at random in the window: what they found is fixed and has tests.
- Every fit function finds the right parameters again from its own guess, whatever the units.

## Never tried

- The app used by a person on macOS and Linux.

## To publish

1. Tag `v0.1.0` (the same as `__version__`): it prepares a draft release with packages and checksums. Publishing it is a manual
   step.
2. In *Settings > Security* of the repository, enable *Private vulnerability reporting*, mentioned in `SECURITY.md`.
3. The repository is private: the links in the app and in the README work for others only once it is public.

The packages are not signed: Windows and macOS show a warning. Signing needs paid certificates.

## Ideas for later

- Dragging columns onto a graph.
- 3D surfaces.
- Cursors saved with the project.
- Comparing more than two groups (ANOVA).
- Live acquisition from instruments (serial port, VISA).
- More languages for the interface.

## Decisions

- Python + Qt, not Rust: heavy calculations and drawing are already compiled code, and scripts need Python.
- `log` is refused in formulas because it is ambiguous: write `ln` or `log10`.
- Arrays are immutable: a change replaces them, so undo shares them without copying.
- Everything in the repository is in English: code, comments, documents, commits. The only exception is the translation of the
  interface: `locales/` and the texts of the installers.
- Scripts inside a project never start by themselves when it is opened.
