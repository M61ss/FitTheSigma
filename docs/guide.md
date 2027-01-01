# User guide

FitTheSigma takes you from measurements to a finished figure: import data, plot them, fit a function,
export. This page follows that path, then covers analysis, scripts and every shortcut.

- [Quick start](#quick-start)
- [Tables](#tables)
- [Measuring](#measuring)
- [Uncertainties](#uncertainties)
- [Graphs](#graphs)
- [Fits](#fits)
- [Analysis](#analysis)
- [Images and matrices](#images-and-matrices)
- [Exporting](#exporting)
- [Projects and safety](#projects-and-safety)
- [Scripts](#scripts)
- [Shortcuts](#shortcuts)

## Quick start

1. Drop a data file on the window, or press Ctrl+I. Or make a table with Ctrl+T and paste cells from a spreadsheet.
2. Select the columns to plot and press **Plot**. The first selected column is x. To add a column to a graph that is already
   open, drag its heading there.
3. Open the **Fit** panel (Ctrl+F), choose a function and press **Fit**.
4. Press Ctrl+E to export the figure.

**Help > Examples** opens four small projects with simulated data. Ctrl+K finds any command by name.

## Tables

Files that can be imported:

| Kind | Extensions |
| --- | --- |
| Text | `.csv` `.txt` `.dat` `.tsv` `.asc` `.prn` |
| Excel | `.xlsx` `.xlsm` |
| Igor Pro | `.ibw` `.pxp` `.itx` |
| HDF5 | `.h5` `.hdf5` `.nxs` |
| MATLAB | `.mat` |
| NumPy | `.npy` `.npz` |
| Images | `.png` `.jpg` `.tif` `.bmp` |

Separator, decimal comma, header and units are detected. If a file is read wrongly, use
**File > Import text with options**. A header such as `V (mV)` or `V [mV]` gives the name `V` and the unit `mV`.

Numbers can be typed with a point or a comma. The heading of each column shows its uncertainty or its formula.
Right-click a heading or a row to sort, insert, delete, or exclude points from fits. Excluded points stay in the
table and appear hollow in graphs.

### Calculated columns

Press **Formula** and write an expression with the names of the columns:

```text
4*pi^2*L/T^2
ln([V 300 K] / 2)
where(t > 5, V, 0)
```

- `^` is the power. Names with spaces or symbols go in square brackets.
- `log` is refused because it is ambiguous: write `ln` or `log10`.
- Constants: `pi`, `e`, `g_earth`, `c_light`, `h_planck`, `hbar`, `e_charge`, `k_boltz`, `N_avog`, `R_gas`, `G_newton`,
  `eps0`, `mu0`, `m_elec`, `m_prot`, `sigma_sb` (SI units).
- Functions of the whole column: `mean`, `std`, `sum`, `min`, `max`, `median`, `cumsum`, `diff`, `gradient`.

The column updates when its data change.

### Dates and times

Dates (`31/12/2026 14:05`, `2026-12-31T14:05:00`) and times (`1:30:00`) are recognised in files and when you type them in
an empty column. If 03/04 can be read in two ways, look at the first dates after importing. **Properties > Show as**
changes how a column is shown, and also reads a column of text.

Underneath they are seconds, so formulas work: `t - min(t)` is the time from the start. In fits on dates, x is counted
in seconds from the first date of the column, which is written under the result.

## Measuring

**Data > Read from an instrument…** fills a table while an instrument measures. It works with anything that sends its readings
as lines of text: an Arduino, a balance or a multimeter on a serial port, and instruments on USB, GPIB or the network that
follow the VISA standard.

1. Choose the serial port, or press **Search** to look for VISA instruments (this asks the devices on your local network). An
   address can also be typed: `COM3`, `/dev/ttyUSB0`, `TCPIP::192.168.1.5::INSTR`, `socket://192.168.1.5:5025`.
2. Set the speed given in the manual. It only matters on serial ports.
3. If the instrument sends by itself, leave the question empty. If it must be asked, write what it expects, such as
   `MEAS:VOLT?` or `READ?`, and how often to ask.
4. Press **Start measuring**. A table and a graph appear and grow. **Stop measuring** is above the documents.

Each line becomes a row with the time in seconds and the numbers in the line: `1.5, 2.5`, `1,5; 2,5` and `T=23.5 C; RH=40 %` are
all understood. The first line with numbers decides the columns; a value that is missing later leaves an empty cell. When the
instrument sends by itself, its first line is skipped, because it may have lost its beginning.

Meanwhile the app works as usual: add calculated columns, fit, change the graph. Undo never takes away measured rows, unless it
goes back to before the measurement. Everything that arrives is also in the copy made every minute.

For USB and GPIB, install the VISA library of the maker of the instrument (NI, Keysight, Rohde & Schwarz). Serial ports and
the network need nothing else. On Linux your user must be allowed to use serial ports: usually that means the group `dialout`.

## Uncertainties

Select a column and open **Properties > Uncertainty**. It can be the same for all values, a percentage, taken from
another column, or, for calculated columns, propagated from the columns used. Error bars and fits use it
automatically.

Propagation is linear and assumes independent quantities. The **uncertainty calculator** (Ctrl+U) does it for a
single formula and shows how much each quantity weighs on the result.

## Graphs

| To do this | Do this |
| --- | --- |
| Move the view | Drag. Drag along an axis to move only that axis |
| Zoom | Wheel, or Shift+drag over an area. Wheel over an axis zooms that axis |
| Show everything again | Double-click, or Ctrl+0 |
| Choose the x range for fits | Range tool, then drag. Its edges can be moved |
| Leave a point out of fits | Exclude tool, then click the point. Click again to include it |
| Measure on a curve | Cursor tool (Ctrl+J): see [below](#cursors) |
| See the values along a line of an image | Profile tool, then drag the line |
| Change an axis, a trace or the figure | Double-click it |
| Move legend or text | Drag it |
| Add data | Drag the headings of selected columns from a table: onto the curves to add them, onto the x axis to use one as x, beside the panel for an axis on the right |
| Compare many curves | **Graph > Stack curves…** draws each one above the one before |

**Properties** holds the rest: colours, markers, lines, logarithmic scales, second vertical axis, grids of panels,
figure size in millimetres. The figure on screen is the figure you export, at the same proportions.

### Cursors

With the cursor tool, click a point of a curve for cursor A and another for B. Above the graph you read both positions, their
differences, the slope between them, 1/Δx (the frequency, if they mark one period) and the mean of the points in between.

Drag a cursor, or move the active one with the arrow keys: left and right go from point to point (ten at a time with Shift),
up and down change curve, A and B choose the cursor. On fits and functions cursors stand anywhere. **Use as range** makes fits
and analysis use only the data between them. Cursors are saved with the project. They are not drawn on exported figures.

### Names along the axis, and box plots

If x is a column of text, its names stand along the axis. Bars of several columns are drawn side by side, with their error bars.

**Box plot** summarises many values: the box goes from the first to the third quartile, the line is the median, the whiskers
reach the last value within 1.5 times the height of the box, and the values beyond them are drawn one by one. There are two ways:

- x is a column with the group of each value, such as the name of the sample: one box for each group.
- x is **One box for each column**: the columns stand side by side.

Move the pointer over a box to read its numbers.

In labels, legends and text: `x^2` raises, `V_{max}` lowers, `*text*` is italic, `\alpha` writes α.

## Fits

Choose data and function in the **Fit** panel and press **Fit**. Starting values are estimated from the data. To set
them yourself, press **Guess**: the dashed curve on the graph shows what they give, and you can edit them, hold them
fixed, or set limits.

**Your formula** accepts any formula in x: every other name becomes a parameter. `A*exp(-x/tau) + C` has A, tau and C.

How the numbers are obtained:

- With uncertainties, χ² is minimised with weights 1/σ². Uncertainties on x are included through the slope of the
  function (effective variance). Errors of the parameters come from the uncertainties you gave and are not rescaled.
- Without uncertainties all points weigh the same, and the errors come from the scatter of the points.
- **Errors by simulation** fits 500 simulated data sets and looks at how much the parameters move. It is slower, but
  right also when the errors are not symmetric: compare the 68% interval with the value ± error.
- The p-value is the probability of a χ² at least this large if the function is right and the uncertainties are
  correct. The sentence under the result says it in words.
- **Confidence band**: where the curve is. **Prediction band**: where new points would fall. The default level is 68.27%.

If data change after a fit, the panel says so.

### Several curves at once

**Analysis > Fit several curves** (Ctrl+M) applies the function chosen in the Fit panel to several columns. Tick the
parameters that must be the same for all the curves, such as a common time constant: the curves are then fitted
together. The results also go in a table, one row for each curve. If the names of the columns contain a number
(`V 300 K`, `V 350 K`), it gets a column of its own, ready to plot the parameters against it.

## Analysis

The **Analysis** menu and panel work on the chosen columns and range. Results go in a new table and, if wanted, in a graph.

| Group | Operations |
| --- | --- |
| Signal | smooth, low-pass, high-pass and band filters, Fourier transform, averaged spectrum (Welch), spectrogram, correlation, autocorrelation, envelope |
| Calculus | derivative, integral |
| Reshape | interpolate, average in groups, normalize, remove baseline |
| Peaks and distributions | find peaks, histogram, level crossings |
| Statistics | describe, weighted mean, linear correlation, t-tests, compare two columns, compare groups (ANOVA), normality |

### Comparing groups

**Compare groups (ANOVA)** answers: do several groups have the same mean? The groups are columns side by side, or one column of
values with the group of each in another column. There are three tests:

- **ANOVA**, when the groups scatter by similar amounts. The result includes the Levene test, which checks this.
- **Welch**, when they do not.
- **Kruskal–Wallis**, on ranks, when the values are far from Gaussian.

A small p-value says that at least one group differs. The table says which: it compares the groups two by two (Tukey–Kramer,
Games–Howell, or Mann–Whitney with the correction of Holm), and its p-values already take the number of comparisons into account.

## Images and matrices

Images and two-dimensional data become matrices with their own x and y scales. They can be drawn as an image, with
contour lines, on a linear or logarithmic colour scale. **Extract profile** gives one row or column, or the average of all, as a
table. On an image, the profile tool gives the values along any line you drag; the next line updates the same table and graph.

**Surface** draws a matrix as a surface in space; an image becomes one, and back, with **Properties > Surface in space**. Drag it
to turn it, or use the arrow keys; a double-click puts it back. The pointer reads x, y and z. Very large matrices are drawn with fewer
patches, each with the mean of its cells: the image shows every detail, the surface shows the shape.

**Data > Matrix from columns…** makes a matrix from three columns x, y, z. Points already on a regular grid keep it. The others
are interpolated, or averaged in each cell. Where there are no points around, the matrix stays empty.

**Analysis > Matrices** smooths, subtracts a background (a plane, a curved surface, the mean of each row), and calculates slope,
Fourier transform, averages of blocks, or a formula: `z` is the value of a cell, `x` and `y` its position, and other matrices of
the same size go by name, as in `z - [Dark]`. The result is always a new matrix.

## Exporting

| Format | Use it for |
| --- | --- |
| PDF, SVG | LaTeX, print, editing. Text stays text, lines stay sharp |
| PNG, TIFF, JPEG | Word, slides, journals that want pictures; 150 to 1200 dpi |

The size is the one in **Properties > Figure**: 85 mm fits one column of most journals. Tables export as CSV, Excel or
tab-separated text, with point or comma. **Copy as picture** (Ctrl+Shift+C) puts the figure on the clipboard.

## Projects and safety

A `.sigma` project keeps tables, graphs, fits, notes and scripts in one file. It is a ZIP archive with JSON and
NumPy arrays, readable without this app. Undo goes back 100 steps.

Unsaved work is copied every minute. After a crash the app offers the copy at the next start.

Opening a project never runs its scripts: a script runs only when you press **Run**. Before running a script written by
someone else, read it: like any Python program it can touch your files.

## Scripts

Everything the window does is a command of the object `sp`. The console (Ctrl+3) shows each command as you work, and
**Scripts > Script from the history** turns the session into a script. `np` is NumPy and `scipy` is SciPy.

```python
sp.new_table("Run", {"t (s)": np.arange(0, 10, 0.5), "V (V)": 5 * np.exp(-np.arange(0, 10, 0.5) / 3) + 0.2})
sp.column("Run", "V", uncertainty=0.05)
graph = sp.plot("Run", "t", "V")
fit = sp.fit("Run", "t", "V", "exp_offset", graph=graph, residuals=True)
print(fit["tau"], fit.errors["tau"])
```

The same operation on every file of a folder:

```text
from pathlib import Path

for path in sorted(Path("C:/data").glob("*.csv")):
    for name in sp.load(path):
        x, y = sp.table(name).columns[:2]
        fit = sp.fit(name, x, y, "gauss")
        print(name, fit["mu"], fit.errors["mu"])
```

A table read and changed by hand:

```python
t = sp.table("Run")
print(t.columns, t["V"].mean())
t["P (W)"] = t["V"] ** 2 / 50
sp.add_column("Run", "ln V", formula="ln(V)")
```

Several commands as one undo step; if one fails, none is applied:

```python
with sp.group("Prepare"):
    sp.exclude("Run", [0, 1])
    sp.sort("Run", "t", descending=True)
```

Fits with starting values, fixed parameters, a formula, and shared parameters:

```python
sp.fit("Run", "t", "V", "A*exp(-x/tau) + C", start={"tau": 2}, hold={"C": 0.2}, x_min=1, name="My fit")
t["V2 (V)"] = 2 * t["V"]
sp.fit_many("Run", "t", ["V", "V2"], "exp", shared=["tau"], summary=True)
sp.fit("Run", "t", "V", "exp_offset", simulate=500)  # errors by simulation
```

Matrices, from scattered points to a profile:

```python
x, y = np.random.default_rng(0).random((2, 500))
sp.new_table("Map", {"x (mm)": x, "y (mm)": y, "T (K)": 300 + 5 * x * y})
m = sp.to_matrix("Map", "x", "y", "T", columns=50, rows=50)
flat = sp.transform(m, "background", method="plane")
sp.plot_matrix(flat, contours=5)
surface = sp.plot_matrix(m, surface=True)
sp.panel(surface, azimuth=-40, elevation=25)
print(sp.table(sp.line_profile(flat, (0.1, 0.1), (0.9, 0.9), width=3)).columns)
```

Groups compared, and x changed for the curves of a graph:

```python
sp.new_table("Samples", {"A": [5.1, 4.9, 5.0], "B": [5.6, 5.5, 5.8], "C": [5.0, 5.2, 4.9]})
print(sp.analyze("anova", "Samples", None, ["A", "B", "C"]).numbers["p-value"])
sp.add_column("Run", "t2", unit="ms", formula="1000*t")
sp.against(sp.plot("Run", "t", "V"), "Run", "t2")
```

An instrument, read from a script. `ask` and `read` return `None` if nothing arrives in time:

```text
with sp.instrument("COM3", baud=115200) as meter:
    sp.new_table("Scan", {"set (V)": [], "I (A)": []})
    for volt in np.arange(0, 5, 0.1):
        meter.write(f"VOLT {volt:.2f}")
        sp.append("Scan", {"set": volt, "I": float(meter.ask("MEAS:CURR?"))})
```

Main commands. `help(sp.fit)` in the console explains each one.

| Command | What it does |
| --- | --- |
| `load`, `load_text`, `export` | read data files, write figures and tables |
| `new_table`, `table`, `add_column`, `set_column`, `column` | tables and columns |
| `exclude`, `sort`, `insert_rows`, `delete_rows` | rows |
| `instrument`, `append` | talk to an instrument, add rows while measuring (without an undo step) |
| `plot`, `plot_function`, `plot_matrix` | make graphs |
| `against`, `cursor`, `style`, `stack`, `axis`, `panel`, `graph`, `layout`, `annotate` | change graphs |
| `fit`, `fit_many`, `analyze` | analysis |
| `new_matrix`, `to_matrix`, `matrix`, `transform`, `profile`, `line_profile` | matrices |
| `new`, `open`, `save`, `undo`, `redo` | project |

Functions for `fit`: `line`, `proportional`, `constant`, `poly` (with `degree=3`), `exp`, `exp_offset`, `exp_double`,
`gauss`, `lorentz`, `voigt`, `lognormal`, `multi_peak` (with `shape="gauss", count=2, baseline=1`), `sine`,
`damped_sine`, `power`, `log`, `sigmoid`, `hill`, or a formula.

Operations for `analyze`: `smooth`, `filter`, `fft`, `welch`, `spectrogram`, `correlate`, `autocorrelation`,
`envelope`, `derivative`, `integral`, `interpolate`, `average`, `normalize`, `baseline`, `peaks`, `histogram`,
`crossings`, `describe`, `weighted_mean`, `correlation`, `t_test`, `compare`, `anova`, `normality`.

Operations for `transform`: `smooth`, `background`, `gradient`, `scale`, `bin`, `turn`, `fft`, `formula`.

```python
out = sp.analyze("describe", "Run", None, "V")
print(out.numbers["Mean"])
```

## Shortcuts

| Keys | Command |
| --- | --- |
| Ctrl+K | Search a command |
| Ctrl+N, Ctrl+O, Ctrl+S, Ctrl+Shift+S | New, open, save, save as |
| Ctrl+I, Ctrl+E | Import, export |
| Ctrl+Z, Ctrl+Y | Undo, redo |
| Ctrl+T, Ctrl+Shift+F | New table, calculated column |
| Ctrl+G, Ctrl+0 | New graph, show all data |
| Ctrl+J | Cursors |
| Ctrl+F, Ctrl+M | Fit panel, fit several curves |
| Ctrl+U | Uncertainty calculator |
| Ctrl+Shift+C | Copy the figure |
| Ctrl+1, Ctrl+2, Ctrl+3 | Show or hide project, tools, console |
| F5 | Run the script |

On macOS use Cmd instead of Ctrl.
