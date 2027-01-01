# Changelog

Notable changes for people who use the app. Versions follow [semantic versioning](https://semver.org).

## Unreleased

- Read from an instrument: serial ports (Arduino, multimeters, balances) and VISA instruments fill a table and a graph while they
  measure. Undo never takes measured rows away.
- Matrices as surfaces in space, to turn with the mouse and export in PDF and SVG like any figure.
- Compare groups: ANOVA, Welch and Kruskal–Wallis, with a table that compares the groups two by two.
- Columns can be dragged from a table onto a graph: to add curves, to change x, or for an axis on the right.
- Cursors are saved with the project.
- The interface also speaks French, German and Spanish.
- A damaged project with residuals of an incomplete fit now opens.
- In Italian, errors in scripts now give the line in Italian, and the menus Analisi and Aiuto have different keys.

## [0.1.0] - 2027-01-01

First version.

- Tables with calculated columns, units, and uncertainties that propagate by themselves.
- Import from text, Excel, Igor Pro, HDF5, MATLAB, NumPy and images, with automatic detection of the format of text files.
- Graphs with error bars, logarithmic scales, second axis, grids of panels, images and contour lines.
- Columns of dates and times, with suitable axes; fits on dates count the seconds from the first one.
- Curves that can be scaled, shifted or stacked to compare them.
- Fits with 17 built-in functions, multi-peak models and your own formulas, using uncertainties on x and y; confidence and
  prediction bands; residuals; errors by simulation; several curves with shared parameters.
- 23 analysis operations: smoothing, filters, spectra, spectrogram, envelope, peaks, histograms, statistics and more.
- Cursors that measure on the curves of a graph: differences, slope, frequency, mean.
- Names along an axis, bars side by side, box plots.
- Matrices from scattered points, with 8 operations (background, smoothing, Fourier transform, formulas…) and profiles along
  any line.
- Export to PDF, SVG, PNG, TIFF, JPEG, CSV and Excel.
- Python console and scripts; the history of a session is a script that repeats it.
- For Windows also a ZIP that runs without installing.
- Uncertainty calculator, notes, recovery after a crash, light and dark theme, English and Italian.
