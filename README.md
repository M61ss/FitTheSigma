<img src="src/fitthesigma/resources/icon.png" width="96" alt="">

# FitTheSigma

[![Tests](https://github.com/M61ss/FitTheSigma/actions/workflows/tests.yml/badge.svg)](https://github.com/M61ss/FitTheSigma/actions/workflows/tests.yml)

A free desktop app for scientific data: import measurements, fit them with their uncertainties, and export figures ready
for a paper or a lab report. For Windows, macOS and Linux.

![The pendulum example: a table, a straight-line fit with residuals and the fit panel](docs/images/pendulum.png)

## What it does

- **Uncertainties everywhere.** Give a column its uncertainty once. Calculated columns propagate it, graphs draw it, fits
  weigh with it, on y and on x.
- **Fits you can trust and read.** 17 functions, several peaks at once, or your own formula. Values rounded with their
  errors, χ² and p-value explained in a sentence, residuals and bands with a click. Errors by simulation when the usual ones are
  not enough. Several curves can share parameters.
- **Figures as you see them.** Sizes in millimetres, vector PDF and SVG, pictures up to 1200 dpi. The screen shows exactly
  what is exported.
- **Your files.** Text with any separator, decimal comma or dates, Excel, HDF5, MATLAB, NumPy, images, and Igor Pro waves and
  experiments.
- **Your instruments.** Anything that sends lines of text over a serial port, USB, GPIB or the network fills a table and a graph
  while it measures.
- **Analysis.** Smoothing, filters, spectra, peaks, baselines, histograms, box plots, statistical tests, ANOVA. Cursors measure on
  the graph; images can be levelled, filtered, cut along any line and seen as surfaces in space.
- **Every click is a script.** The console writes the Python line of each action. Save the history and run it on the next
  data set.
- **Fast.** A graph of a million points redraws in a fraction of a second.
- **Your language.** English, French, German, Italian and Spanish.

![The spectrum example in the dark theme: several peaks fitted on a background](docs/images/spectrum.png)

## Install

Get the file for your system from [Releases](https://github.com/M61ss/FitTheSigma/releases):

| System | File | Notes |
| --- | --- | --- |
| Windows 10 or 11 | `…-windows-setup.exe` | No administrator rights needed. The app is not signed: if Windows shows a warning, choose *More info*, then *Run anyway* |
| macOS | `…-macos-….dmg` | Drag the app to Applications. It is not signed: the first time, allow it in *System Settings > Privacy & Security* |
| Linux | `…-linux-….tar.gz` | Extract it and run `./install.sh`. It installs for your user only |

To try it without installing: on Windows extract `…-windows-portable.zip` and open `FitTheSigma.exe`; on Linux open
`FitTheSigma` in the extracted folder; on macOS open the app from the disk image.

Or, with Python 3.11 or later:

```sh
pip install git+https://github.com/M61ss/FitTheSigma.git
fitthesigma
```

## Learn

The [user guide](docs/guide.md) goes from the first graph to scripts. The app opens on four examples to explore.

## Take part

Bug reports, files that are read badly and ideas are as useful as code. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to
start, how the code is organised, and how to add a function, a format or a language.

## Licence

[MIT](LICENSE). The packages include other software listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

FitTheSigma is an independent project. Excel, MATLAB, Igor Pro and the other products named here are trademarks of their
owners, who have no part in it: they are named only to say which files can be opened.
