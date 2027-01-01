# Third-party software

FitTheSigma is released under the MIT licence (see `LICENSE`). The packages to download also contain the following software, each
under its own licence. The texts are in the `licenses` folder inside the app (*Help > About > Licences* opens it); those that
the components do not ship themselves are in [packaging/licenses](packaging/licenses).

| Software | Licence | Source code |
| --- | --- | --- |
| Qt 6 | LGPL 3.0 | <https://download.qt.io/official_releases/qt/> |
| PySide6 (Essentials), Shiboken6 | LGPL 3.0 | <https://download.qt.io/official_releases/QtForPython/> |
| igor2 | LGPL 3.0 or later | <https://github.com/AFM-analysis/igor2> |
| Python | PSF License 2.0 | <https://github.com/python/cpython> |
| NumPy | BSD 3-Clause | <https://github.com/numpy/numpy> |
| SciPy | BSD 3-Clause | <https://github.com/scipy/scipy> |
| h5py | BSD 3-Clause | <https://github.com/h5py/h5py> |
| HDF5 | BSD 3-Clause | <https://github.com/HDFGroup/hdf5> |
| openpyxl, et_xmlfile | MIT | <https://foss.heptapod.net/openpyxl/openpyxl> |
| contourpy | BSD 3-Clause | <https://github.com/contourpy/contourpy> |
| Pillow | MIT-CMU | <https://github.com/python-pillow/Pillow> |
| pySerial | BSD 3-Clause | <https://github.com/pyserial/pyserial> |
| PyVISA | MIT | <https://github.com/pyvisa/pyvisa> |
| PyVISA-py | MIT | <https://github.com/pyvisa/pyvisa-py> |
| typing_extensions | PSF License 2.0 | <https://github.com/python/typing_extensions> |
| PyInstaller bootloader | GPL 2.0 or later, with an exception for packaged apps | <https://github.com/pyinstaller/pyinstaller> |

These contain in turn the work of others:

- **Qt**: `QT_NOTICES.txt` lists it, with FreeType, HarfBuzz, libpng, PCRE2 and more. This software is based in part on the work
  of the Independent JPEG Group. Portions of it are copyright © The FreeType Project (<https://freetype.org>), all rights reserved.
- **Python**: `PYTHON_INCORPORATED.rst`, with OpenSSL, libffi, zlib, expat and more.
- **NumPy, SciPy, Pillow**: in their own licence files, with OpenBLAS, LAPACK, the GCC runtime libraries and more.
- **Linux package**: some libraries of Ubuntu under permissive licences, with their notices in `licenses/system`.

**LGPL components.** Qt, PySide6, Shiboken6 and igor2 are not modified. The first three are separate shared libraries inside the
app folder and can be replaced with compatible versions. To use a modified igor2, rebuild the app: its complete source and the
recipe (`packaging/`) are public. The licence of FitTheSigma puts no limit on modifying these libraries or on reverse engineering
to debug such changes.

The colour maps viridis, magma and cividis are public research work, re-sampled.

FitTheSigma is an independent project. Excel, MATLAB, Igor Pro and the other products named in it are trademarks of their owners,
who neither take part in it nor endorse it: they are named only to describe which files can be opened.
