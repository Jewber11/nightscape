PYTHON ?= /usr/bin/python3
PREFIX ?= /usr/local
PACKAGE := $(DESTDIR)$(PREFIX)/lib/nightscape
DATA := $(DESTDIR)$(PREFIX)/share

.PHONY: all check test fixtures desktop deb install
all: check

check:
	$(PYTHON) -m compileall -q nightscape fixtures
	$(PYTHON) -m nightscape.cli diagnostics

test:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 QT_QPA_PLATFORM=offscreen $(PYTHON) -m unittest discover -s tests -v

fixtures:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PYTHON) -m fixtures.generate build/fixtures

desktop:
	$(PYTHON) -m nightscape.desktop

deb:
	./packaging/build-deb.sh

install:
	install -d "$(PACKAGE)" "$(DESTDIR)$(PREFIX)/bin" "$(DATA)/applications" \
		"$(DATA)/mime/packages" "$(DATA)/icons/hicolor/scalable/apps" "$(DATA)/doc/nightscape/results"
	find nightscape -type f -name '*.py' -exec install -D -m 644 '{}' "$(PACKAGE)/{}" \;
	install -m 755 packaging/linux/nightscape packaging/linux/nightscape-cli "$(DESTDIR)$(PREFIX)/bin/"
	install -m 644 packaging/linux/org.nightscape.Nightscape.desktop "$(DATA)/applications/"
	install -m 644 packaging/linux/org.nightscape.Nightscape.xml "$(DATA)/mime/packages/"
	install -m 644 packaging/linux/org.nightscape.Nightscape.svg "$(DATA)/icons/hicolor/scalable/apps/"
	install -m 644 README.md IMPLEMENTATION_STATUS.md docs/*.md "$(DATA)/doc/nightscape/"
	install -m 644 docs/results/*.json "$(DATA)/doc/nightscape/results/"
