# Build, run, and install

Nightscape requires Python 3.11 or newer, PyQt6 Qt Widgets, NumPy, Pillow, LibRaw, libtiff, CFITSIO, and LittleCMS. The desktop uses the installed Qt platform plugin and software rasterization. GExiv2 is optional for camera metadata.

On Ubuntu 26.04 the packages used here were:

    sudo apt install python3-pyqt6 python3-numpy python3-pil libtiff6 libraw23t64 libcfitsio10t64 liblcms2-2 libgexiv2-2 make

Use your distribution's equivalent package names on older releases. The libraries are discovered through the standard dynamic linker. Qt's xcb and Wayland platform packages follow the system Qt distribution.

    make check
    make test
    make desktop
    make deb

With CMake installed, the equivalent development and test entry points are:

    cmake -S . -B build/cmake -DPython3_EXECUTABLE=/usr/bin/python3
    cmake --build build/cmake
    ctest --test-dir build/cmake --output-on-failure

Install the generated package on a compatible system with:

    sudo apt install ./dist/nightscape_0.1.0_all.deb

The package includes the desktop and CLI launchers, application and icon metadata, MIME registration, and documentation. Package staging requires no system writes. The core source ships in the package.

## Dependency inventory

| Component | Local version | Licensing and role |
| --- | --- | --- |
| Python | 3.14 | PSF. Runtime for the desktop and shared engine. |
| Qt Widgets / PyQt6 | 6.10.2 / 6.10.2 | Qt modules carry upstream Qt terms. PyQt6 is GPLv3 or commercially licensed. The Debian package refers to installed dependencies. Establish appropriate distribution terms for a public release. |
| NumPy | 2.3.5 | BSD-3-Clause. CPU numerical kernels. |
| Pillow | 12.1.1 | HPND. JPEG/PNG, EXIF fallback, and brush rasterization. |
| LibRaw | 0.21.5 | LGPL-2.1 or CDDL-1.0. Camera RAW fallback and support discovery. |
| libtiff | 4.7.0 | Upstream permissive license. Native TIFF I/O and supported DNG strips. |
| CFITSIO | 4.6.3 | Upstream NASA/HEASARC terms. FITS I/O and solver star tables. |
| LittleCMS | 2.17 | MIT. Float ICC conversion, output profiles, and print proofing. |
| GExiv2 / Exiv2 | system GExiv2 / 0.28.8 | GExiv2 LGPL and Exiv2 upstream GPL terms. Optional read-only metadata. |
| GraXpert | unavailable here | GPLv3 host executable. Version and models are probed. |
| RC Astro | unavailable here | Separately licensed vendor CLI. Tool help and license state are checked per operation. |
| Hugin | unavailable here | GPL host executables for independent geometry, PTO, and remapping. |
| Astrometry.net | unavailable here | GPL solver with separately sourced local indexes. |

The reference workflows were inspected and independently implemented. Nightscape accesses the optional tools through their public interfaces.

- [Sequator introduction](https://sites.google.com/view/sequator/introduction) and [Sequator workflow notes](https://sites.google.com/view/sequator/qa)
- [AstroWizard](https://astrowizard.lukomatico.com/), [StackingWizard](https://astrowizard.lukomatico.com/stackingwizard.html), and [AstroWizard distribution mirror](https://github.com/lukomaticoYT/astrowizard-releases)
- [GraXpert CLI](https://github.com/Steffenhir/GraXpert#command-line-usage) and [standalone RC Astro](https://www.rc-astro.com/stand-alone-rc-astro-tools-installation-instructions/)
- [Hugin scripting](https://hugin.sourceforge.io/docs/manual/Panorama_scripting_in_a_nutshell.html) and [Hugin executor](https://hugin.sourceforge.io/docs/manual/Hugin_executor.html)
- [Astrometry.net local setup](https://astrometry.net/doc/readme.html)
- [Siril photometric calibration](https://siril.readthedocs.io/en/latest/processing/color-calibration/pcc.html) and [Siril spectrophotometric calibration](https://siril.readthedocs.io/en/stable/processing/color-calibration/spcc.html)

## Optional tools

Use **Help → Installed tool capabilities** or **nightscape-cli diagnostics**. Install tools and indexes through their published setup flows. Nightscape launches local binaries and supplies local image paths. Vendor binaries can perform their own license, model and update checks. GraXpert requires an installed model and version. RC Astro activation and model downloads take place through the vendor CLI. Complete vendor setup before working offline.

For Astrometry.net, select a local index configuration and horizontal field bounds. Nightscape passes a star-only XYLS table and validates the returned WCS. Catalogs are explicitly selected local files. The constrained native catalog solver works offline with a regional catalog, approximate pointing, and measured rectilinear field width. To run Hugin, install its command-line tools and choose an empty workspace for separate sky and ground PTOs.
