# Architecture decision record

## Native Qt with a shared Python engine

The project began with only a README. The host has Qt Widgets and PyQt6, NumPy, Pillow and native image libraries. CMake and the Qt C++ development headers are absent. Nightscape uses Python 3.11+, Qt Widgets through PyQt6, and compiled NumPy/native-library kernels. This lets the desktop, CLI, camera decoding, ICC path, and acceptance tests run in the supplied environment. The desktop uses normal Qt model/view, dock widgets, native file dialogs and a CPU viewport. No browser runtime or service is involved.

The engine has no Qt widget dependency. The frontends share the image, recipe, coordinate, calibration, registration, masking, integration, and export code. This preserves an entry point for future native hot kernels under the same data contracts.

LibRaw, LittleCMS, CFITSIO and libtiff use public C APIs via a narrow binding. libtiff handles tiled and scanline 16-bit/float TIFF directly. OpenImageIO, OpenCV, Eigen and ONNX Runtime were considered in the brief. The current build uses installed CPU libraries and maintains an explicit optional model boundary. Hugin and astronomy tools run through argument arrays with process-group cancellation. Commercial components remain separately installed.

Make is the verified build and packaging entry point. CMake provides build, test and install configuration for CMake-equipped hosts. Debian packaging stages source and data under standard Linux installation paths.
