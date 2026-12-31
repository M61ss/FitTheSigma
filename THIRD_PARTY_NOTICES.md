# Third-party software

Plotessa is released under the MIT licence (see `LICENSE`). The installers also contain the
following software, each under its own licence. The full licence texts are in the `licenses` folder
of the installed app.

| Software | Licence | Source code |
| --- | --- | --- |
| Python | PSF License 2.0 | <https://github.com/python/cpython> |
| Qt 6 and PySide6 (Essentials), Shiboken6 | LGPL 3.0 | <https://code.qt.io/cgit/pyside/pyside-setup.git/>, <https://code.qt.io/cgit/qt/> |
| NumPy | BSD 3-Clause | <https://github.com/numpy/numpy> |
| SciPy | BSD 3-Clause | <https://github.com/scipy/scipy> |
| h5py, with HDF5 | BSD 3-Clause | <https://github.com/h5py/h5py>, <https://github.com/HDFGroup/hdf5> |
| openpyxl, et_xmlfile | MIT | <https://foss.heptapod.net/openpyxl/openpyxl> |
| igor2 | LGPL 3.0 or later | <https://github.com/AFM-analysis/igor2> |
| contourpy | BSD 3-Clause | <https://github.com/contourpy/contourpy> |
| Pillow | MIT-CMU | <https://github.com/python-pillow/Pillow> |
| PyInstaller bootloader | GPL 2.0 or later, with an exception for packaged apps | <https://github.com/pyinstaller/pyinstaller> |

**LGPL components.** Qt, PySide6 and Shiboken6 are separate shared libraries inside the app folder and
can be replaced with compatible versions. igor2 is unmodified; since the complete source of Plotessa
Studio and its build recipe (`packaging/`) are public, the app can be rebuilt with a modified igor2.

Plotessa is an independent project. It is not affiliated with or endorsed by WaveMetrics, Inc.
Igor Pro is a trademark of WaveMetrics, Inc., named here only to describe file compatibility.
