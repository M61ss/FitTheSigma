# Architecture

How the code is built, and why. To use the app there is the [guide](guide.md); to contribute, [CONTRIBUTING](../CONTRIBUTING.md).

## In short

```
             ui/  (window, panels, dialogs)          scripts and console of the user
                       \                                     /
                        session.py   ← one method for each command
                       /      |      \            \
              analysis/   plotting/   io/     core/project.py  ← undo, saving
                       \      |      /            /
                        core/model.py  ← tables, graphs, fits
```

Three ideas hold everything up:

1. **A single layer of commands.** The interface never changes the project by itself: it calls a method of `Session`. The
   same method is available to scripts as `sp.method(...)`. Adding a command therefore gives interface, scripts, undo and
   history at once.
2. **Immutable data.** The NumPy arrays of the model are read-only, and are replaced instead of modified. A copy of the
   project shares the arrays, so a copy for every undo step costs very little.
3. **A single drawing.** The same code draws on screen and in PDF, SVG and PNG. This is why the exported figure is identical
   to the one you see.

## What happens when you press "Fit"

1. `FitPanel.fit` (`ui/fit_panel.py`) collects function, starting values and range.
2. `Context.do` (`ui/context.py`) runs the command. If the code raises `FitTheSigmaError`, its text is translated and shown in
   the banner at the bottom of the window.
3. `Session.fit` (`session.py`) has the decorator `@command("Fit")`, which opens `Project.edit`: it first saves a copy of the
   state, then runs the method. If something fails, the state goes back to what it was.
4. `fitting.fit` (`analysis/fitting.py`) does the calculation. It only receives arrays and a function: it knows nothing of
   tables.
5. The result becomes a `Fit` object in the project, and `_draw_fit` adds the curve to the graph.
6. The command is added to the history as a line of Python, for example `sp.fit('Pendulum', 'L', 'T²', 'line')`.
7. `Project.notify` tells whoever watches the project. `Context` joins these notices into one `changed` signal, and every
   visible view redraws. Hidden ones update when they come back into view.

## The modules

### `core/`: the model

| File | Contents |
| --- | --- |
| `model.py` | simple classes (`dataclass`): `Table`, `Column`, `Matrix`, `Graph`, `Panel`, `Trace`, `Axis`, `Fit`… Recalculation of formula columns. Conversion to and from dictionaries |
| `project.py` | everything together: undo steps, notices, reading and writing `.sigma` |
| `expressions.py` | formulas written by the user, and propagation of uncertainties |
| `numbers.py` | reading "1,5" and writing "(9.81 ± 0.05)" with the right digits |
| `times.py` | dates and durations: read as text, stored as seconds, written in ISO format |
| `checks.py` | which values can be used: applied after every command and on opening a file |
| `errors.py` | `FitTheSigmaError`: a problem to explain to the user, not a defect of the program |

Objects have a name, which the user can change, and an `id`, which does not change. Internal links (the column of a trace, the
data of a fit) use the `id`, so renaming breaks nothing. Commands use names, so they read well.

**Formulas.** A formula is stored in the project file and recalculated on opening, so it must not be able to run other code.
The text becomes a syntax tree (`ast`) and every node must appear in a list of allowed ones: numbers, operators, known names,
calls to known functions. Everything else is refused before calculating. The number of arguments is checked too, because NumPy
takes an extra one as the place to write the result.

**Files that may be hostile.** `project.read_state` refuses arrays whose declared size is not that of their data, reads each
array once however many times it is mentioned, and passes every item to `checks.damaged`, so the drawing code can trust what it
gets. HDF5 links to other folders are ignored, texts written to Excel stay texts, and names that reach a label or a tooltip are
never read as HTML (`widgets.label`, `widgets.plain_tip`). `tests/test_safety.py` holds the cases, and also damages real projects
at random.

**What is calculated again.** Arrays never change in place, so a table with the same arrays, formulas and uncertainties gives
the same results: `Table.state` sums that up. `Project` uses it to recalculate only the tables that changed, `Source` to keep
curves, uncertainties and limits. Changing a colour with a million points on screen costs only the drawing.

**Uncertainties.** `propagate` moves each quantity by its uncertainty, up and down, and adds the effects on the result in
quadrature. This works for any formula without deriving by hand. Functions of the whole column (`mean`, `cumsum`…) mix the
rows, so uncertainty is not propagated past them.

**Dates and times.** A column of dates holds ordinary numbers, the seconds since 1970; `Column.display` only says how to show
them. So formulas, sorting and drawing have no special cases. The exceptions are axis ticks (`_time_ticks`) and fits: a
function of 1.7 billion seconds would make no sense, so x starts at the first date (`Fit.x_origin`). Time zones are not
converted: the graph shows the hours written in the file.

**`.sigma` files.** A ZIP with `project.json` and a `.npy` file for each array. Saving writes a temporary file next to the
original and then swaps them: an interruption cannot leave half a file. When reading, `allow_pickle=False` prevents code from
running. Increase `FORMAT_VERSION` when earlier versions could no longer read the file.

### `analysis/`: the calculations

| File | Contents |
| --- | --- |
| `models.py` | fit functions: displayed formula, parameters, calculation, guess of the starting values, units of the parameters |
| `fitting.py` | least squares, fits of several curves, confidence bands, errors by simulation |
| `operations.py` | transforms, filters, peaks, statistics… each declared with `@operation` |
| `matrices.py` | the same for matrices, plus the way from points to a matrix and to a profile |
| `report.py` | the results in words |

**Fits.** They use `scipy.optimize.least_squares`. The starting values must not depend on units or on the number of points:
tests try 1e-12 and 1e6, 25 points and 40,000. SciPy is written `scipy.signal.x`, not imported by parts, because it takes seconds
to load: `app.py` does it in the background once the window is open. With uncertainties on x, the weight of each point comes from
`σ² = σy² + (f'(x)·σx)²`, recalculated at every step. Parameters are divided by their starting size, otherwise values such as
1e-19 next to 300 would prevent convergence. The covariance comes from the singular value decomposition of the Jacobian,
which also reveals parameters that cannot be determined.

**Several curves.** `fit_together` joins the points of all the curves and builds a single function, whose parameters are the
shared ones plus a set of the others for each curve. Then it calls the ordinary `fit`: there is no second algorithm to maintain.

**Errors by simulation.** `simulate` takes the fitted curve as true, scatters the points around it with the given uncertainties
(or with the residuals, if there are none), fits again and measures how much the parameters move. The random numbers are always
the same, so the result can be reproduced.

**Operations.** The `@operation` decorator declares name, group and options. The menu, the form in the Analysis panel and
`sp.analyze` come from there. `matrices.py` has a catalogue of its own, for `sp.transform` and the panel of a matrix; the form is
the same (`ui/options.py`).

### `io/`: the files

`readers.read` chooses the reader from the extension and returns `Loaded` objects (columns or a matrix). For text, `detect`
chooses separator, decimal mark, header and units by trying the alternatives and judging which gives the most regular table.
Regular numeric files take a fast path through NumPy.

`instruments.py` talks to instruments in lines of text, through pySerial or PyVISA. `Listener` is a thread that only reads and puts
(time, numbers) in a queue: it never touches the project, which belongs to the thread of the interface. `Fields` finds the numbers;
the first line fixes their places, so a faulty sensor cannot move the values of another to its column.

### `plotting/`: the figures

| File | Contents |
| --- | --- |
| `source.py` | from traces to arrays ready to draw, remembering the results already calculated |
| `ticks.py` | automatic ranges and round ticks: linear, logarithmic, dates and durations |
| `markup.py` | `x^2`, `V_{max}`, `\alpha`: parsing and layout of text |
| `figure.py` | the drawing with `QPainter` |
| `surface.py` | surfaces in space: projection, patches from the farthest to the nearest, walls and axes |
| `export.py` | PDF, SVG, PNG, TIFF, JPEG |
| `colors.py` | palette and colour maps |

Everything is measured in twentieths of a point, and the caller applies the scale. With many points, only what can be told
apart is drawn: for a line, the minimum and maximum of each pixel; for markers, above 20,000, a small image. A million points
redraw in 0.1 to 0.3 s.

`Trace.factor` and `Trace.offset` move only the drawing: `Source` applies them to the arrays ready to draw, while fits and
analysis always read the original data.

**Names along an axis.** A trace whose x is a column of text gets the positions 0, 1, 2… `Source.names` collects the names of all
the traces that share the axis, so the same name stands in the same place, and `Source._slot` makes room for bars side by side.
From there on everything works with numbers; only `ticks.py` writes names. A box plot is a trace with `shape="box"`: `Source.boxes`
groups the values by x and calculates the quartiles once.

**Surfaces.** A matrix seen in space is still drawn with `QPainter`, not with OpenGL: so it goes to PDF and SVG like everything else, and
the packages need no graphics libraries. `View` projects without perspective and sorts the patches from the farthest to the nearest.
At most 90 × 90 patches are drawn, and larger matrices are averaged first: with more, the patches would be smaller than what can be
seen, and turning would be slow.

Drawing also returns the geometry (`PanelGeometry`): where panels, legends and texts are. The interface uses it to know what is
under the pointer.

### `ui/`: the interface

| File | Contents |
| --- | --- |
| `context.py` | what everything shares: session, selection, x range, signals |
| `main_window.py` | menus, toolbar, side-by-side tabs, opening and saving |
| `table_editor.py`, `graph_editor.py`, `text_editors.py` | the editors in the tabs |
| `columns.py` | dragging columns from a table to a graph: what is carried, and what happens where it is dropped |
| `cursors.py` | cursors A and B: where they are and what they measure; `graph_editor.py` draws and moves them |
| `recorder.py`, `measuring.py` | moving readings from an instrument to a table; the dialog and the bar of a measurement |
| `properties.py`, `fit_panel.py`, `analysis_panel.py`, `options.py` | the panels on the right |
| `console.py` | console and scripts |
| `dialogs.py`, `widgets.py`, `icons.py`, `theme.py` | dialogs and common pieces |
| `recovery.py`, `settings.py` | safety copies, preferences |

Moving and zooming a graph uses `Session.view`, which makes no undo steps: otherwise every movement would make one. Cursors (`Session.cursor`) work the same way, and undo leaves them where
they are.

**Measuring.** Every 0.2 s `Recorder` empties the queue of the `Listener` and calls `Session.append`, which adds rows without an undo
step. `Project.extend` adds them to the states kept for undo and redo too, otherwise undoing a change of colour would throw away
measured data. The arrays are shared between states, so each is made longer only once. If drawing is slow the pause grows, so that
the window always answers. Views are refreshed while a person is typing: fields being edited keep their text
(`widgets.being_typed`). The recorder belongs to `Context` and survives a change of theme or language.

**Console.** User code runs in the same process and thread as the interface, so it can use `sp` without synchronisation. To
keep the window alive and make **Stop** work, `sys.settrace` checks every line that runs. A single long calculation inside
NumPy cannot be interrupted halfway.

**Language and theme.** When they change, `Application.rebuild` makes a new window on the same session. It is simpler and
safer than updating every text in place.

### Translations

The English text in the code is the key: `tr("New table")`. Messages with variable parts (`There is no table called "x"`) are
recognised with templates such as `There is no table called "{name}"`. So `core/` and `analysis/` write errors in plain English
and know nothing about languages. For every language, `tests/test_i18n.py` reads the code and fails if a translation is missing or no longer used.

## Tests

| File | What it checks |
| --- | --- |
| `test_core.py`, `test_session.py` | model, formulas, undo, commands, history that can be run again |
| `test_fitting.py`, `test_operations.py`, `test_matrices.py` | results against published reference values (NIST, York) or exact ones |
| `test_io.py` | reading files of several kinds, and oddities |
| `test_instruments.py` | instruments played by a small server on the same computer; rows that arrive while undoing |
| `test_times.py` | dates and durations, from the file to the axis |
| `test_plotting.py` | ticks, text, export |
| `test_safety.py` | hostile and damaged files end in a message |
| `test_ui.py` | the real window, with simulated keys and mouse |
| `test_i18n.py`, `test_docs.py` | complete translations, working examples in the guide |

Qt runs on the `offscreen` platform, without showing windows. On Windows that platform does not find fonts by itself:
`tests/conftest.py` sets `QT_QPA_FONTDIR`.

## Packages

`packaging/build.py` makes the stand-alone app with PyInstaller, starts it with `--self-test` (opens the examples, exports,
reads back, opens a serial line that leads back to itself) and, with `--package`, produces the files to distribute: an Inno Setup installer and a ZIP to run without installing on Windows, `.dmg` on macOS,
`.tar.gz` with an install script on Linux. GitHub Actions does the same on the three systems for every `vX.Y.Z` tag.

What goes inside is decided in `fitthesigma.spec`: every licence text ends up in `licenses/`, and on Linux only the system
libraries under permissive licences are included. `build.py` stops if a licence is missing or a library must not be there. After
moving to a new version of Qt, run `packaging/qt_notices.py` to collect its notices again.

## Decisions

| Choice | Reason |
| --- | --- |
| Python and Qt, not Rust | the heavy calculations and drawing are already compiled code (NumPy, SciPy, Qt), and scripts need Python anyway |
| Its own drawing, not matplotlib | speed with many points, direct interaction, same result on screen and in print |
| Whole copies of the state for undo | much simpler than an inverse operation for each command, and almost free thanks to shared arrays |
| `log` refused in formulas | natural in some programs, decimal in others: a silent error in the data is worse than a message |
| Fit errors not rescaled when uncertainties are given | they follow from the stated uncertainties; the p-value says whether these are credible |
