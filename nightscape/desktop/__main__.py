"""Launch Nightscape on the local Qt desktop."""
import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

from PyQt6.QtCore import QSettings
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication

from .window import Window, theme


def main(argv=None):
    parser = argparse.ArgumentParser(prog='nightscape', description=__doc__)
    parser.add_argument('path', nargs='*', type=Path, help='Project directory, image or folder to open')
    args = parser.parse_args(argv)
    app = QApplication([sys.argv[0]])
    app.setApplicationName('Nightscape')
    app.setOrganizationName('Nightscape')
    app.setDesktopFileName('org.nightscape.Nightscape')
    app.setWindowIcon(QIcon.fromTheme('org.nightscape.Nightscape'))
    settings = QSettings('Nightscape', 'Nightscape')
    theme(app, not settings.value('appearance/light', False, type=bool))
    window = Window()
    window.show()
    if args.path:
        window.import_paths(args.path)
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
